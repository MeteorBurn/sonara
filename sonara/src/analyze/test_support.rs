//! Signals, configurations and files shared by the tests of the analyzer and of the feature modules.

use std::f32::consts::PI;
use std::path::Path;

use ndarray::Array1;

use super::input::{measure_channels, ChannelMeasures};
use super::*;
use crate::types::Float;

pub(crate) fn sine(freq: Float, sr: u32, dur: Float) -> Array1<Float> {
    let n = (sr as Float * dur) as usize;
    Array1::from_shape_fn(n, |i| (2.0 * PI * freq * i as Float / sr as Float).sin())
}

/// The channel measures of a mono signal, for tests that call the core directly.
pub(crate) fn measured(y: &Array1<Float>, sr: u32, config: &AnalysisConfig) -> ChannelMeasures {
    measure_channels(y.view().insert_axis(ndarray::Axis(0)), sr, config)
        .unwrap()
        .0
}

pub(crate) fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures")).join(name)
}

/// Sum of equal-amplitude pure sines over `dur` seconds at `sr`.
pub(crate) fn chord(freqs: &[Float], sr: u32, dur: Float) -> Vec<Float> {
    let n = (sr as Float * dur) as usize;
    (0..n)
        .map(|i| {
            let t = i as Float / sr as Float;
            freqs
                .iter()
                .map(|&f| (2.0 * PI * f * t).sin())
                .sum::<Float>()
                / freqs.len() as Float
        })
        .collect()
}

/// A C-major triad progression — the authentic cadence I–IV–V–I, repeated
/// `reps` times, as pure sines. The tonic-triad pitch classes dominate:
/// C appears in 3 of 4 chords, G in 3, E in 2, while every non-tonic-triad
/// class (A, F, B, D) appears only once — so chroma top-3 is unambiguously
/// {C, E, G} and the cadence pins the key to C major.
pub(crate) fn c_major_progression(sr: u32, reps: usize) -> Array1<Float> {
    // I: C5 E5 G5 / IV: F4 A4 C5 / V: G4 B4 D5 / I: C5 E5 G5 — voiced in the
    // well-resolved mid register near the octave-weighting centre (~880 Hz)
    // so a fixed 2048-pt FFT resolves each note at 48 kHz without smearing
    // into neighbouring pitch classes.
    let chords: [&[Float]; 4] = [
        &[523.25, 659.26, 783.99],
        &[349.23, 440.00, 523.25],
        &[392.00, 493.88, 587.33],
        &[523.25, 659.26, 783.99],
    ];
    let mut samples: Vec<Float> = Vec::new();
    for _ in 0..reps {
        for c in &chords {
            samples.extend(chord(c, sr, 1.0));
        }
    }
    Array1::from(samples)
}

pub(crate) fn feature_config(names: &[&str]) -> AnalysisConfig {
    AnalysisConfig {
        mode: AnalysisMode::Compact,
        features: Some(names.iter().map(|s| s.to_string()).collect()),
        ..AnalysisConfig::default()
    }
}

pub(crate) const SR: u32 = 22050;

fn write_wav_bytes(
    path: &Path,
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data: &[u8],
) {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let data_len = data.len() as u32;
    let riff_len = 36 + data_len;
    let mut bytes = Vec::with_capacity(44 + data.len());
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_len.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&format_tag.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    bytes.extend_from_slice(data);
    std::fs::write(path, bytes).unwrap();
}

/// Write a standard 16-bit integer PCM WAV file from interleaved samples.
pub(crate) fn write_wav_i16(path: &Path, channels: u16, sample_rate: u32, samples: &[i16]) {
    let mut data = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        data.extend_from_slice(&s.to_le_bytes());
    }
    write_wav_bytes(path, 0x0001, channels, sample_rate, 16, &data);
}

/// Write a standard 32-bit IEEE float WAV file from interleaved samples.
pub(crate) fn write_wav_f32(path: &Path, channels: u16, sample_rate: u32, samples: &[f32]) {
    let mut data = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        data.extend_from_slice(&s.to_le_bytes());
    }
    write_wav_bytes(path, 0x0003, channels, sample_rate, 32, &data);
}

/// Deterministic 2 s pulsed-tone WAV at native 44.1 kHz for fallback tests.
pub(crate) fn write_augment_wav(path: &Path) {
    let samples: Vec<i16> = (0..44_100 * 2)
        .map(|index| {
            let t = index as Float / 44_100.0;
            let beat_phase = (t * 2.0).fract();
            let env = 0.3 + 0.7 * (-9.0 * beat_phase).exp();
            let sample = env
                * (0.4 * (2.0 * PI * 220.0 * t).sin()
                    + 0.25 * (2.0 * PI * 523.25 * t).sin()
                    + 0.15 * (2.0 * PI * 2_093.0 * t).sin());
            (sample * i16::MAX as Float) as i16
        })
        .collect();
    write_wav_i16(path, 1, 44_100, &samples);
}

/// A click every half second, the first at 0.25 s.
pub(crate) fn hpss_click_positions(len: usize) -> impl Iterator<Item = usize> {
    (22050 / 4..len).step_by(22050 / 2)
}

/// Two tones, a click every half second and white noise (32-bit LCG).
pub(crate) fn hpss_mix(secs: usize) -> Array1<Float> {
    let mut state = 20_261_122_u32;
    let mut y = Array1::from_shape_fn(22050 * secs, |i| {
        let t = i as Float / 22050.0;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = (state >> 8) as Float / 8_388_608.0 - 1.0;
        0.4 * (2.0 * PI * 330.0 * t).sin() + 0.2 * (2.0 * PI * 1870.0 * t).sin() + 0.05 * noise
    });
    for i in hpss_click_positions(y.len()) {
        y[i] += 0.9;
    }
    y
}

pub(crate) fn stereo_field_fields(r: &TrackAnalysis) -> [Option<Float>; 4] {
    [
        r.stereo_side_ratio,
        r.stereo_side_ratio_low,
        r.stereo_correlation_mean,
        r.stereo_correlation_p05,
    ]
}

pub(crate) fn wave(freq: f64, t: f64) -> f64 {
    (2.0 * std::f64::consts::PI * freq * t).sin()
}

/// 60 Hz plus 1 kHz: energy in the low band and above it.
pub(crate) fn two_tones(t: f64) -> f64 {
    0.4 * (wave(60.0, t) + wave(1000.0, t))
}

/// Stereo 16-bit 48 kHz WAV, 3 s of `two_tones` with the right channel at half level.
pub(crate) fn write_stereo_field_wav(tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "sonara-stereo-field-{tag}-{}.wav",
        std::process::id()
    ));
    let mut samples = Vec::with_capacity(48_000 * 3 * 2);
    for i in 0..48_000 * 3 {
        let x = two_tones(i as f64 / 48_000.0);
        for level in [1.0, 0.5] {
            samples.push((level * x * 32768.0).round() as i16);
        }
    }
    write_wav_i16(&path, 2, 48_000, &samples);
    path
}
