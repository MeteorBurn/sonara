//! Same-values guard: one synthetic signal through compact, playlist and full;
//! every field of every result must stay bit-identical to
//! `tests/reference_data/same_values.txt`.
//!
//! It does not judge correctness: any change of any value fails it, an
//! improvement as much as a regression. Accept an intended change by
//! rewriting the reference:
//!
//! ```text
//! $env:SONARA_BLESS=1; cargo test -p sonara --test same_values; Remove-Item Env:SONARA_BLESS
//! ```
//!
//! The reference is machine-specific (`sin`/`exp` come from the platform math
//! library, rustfft picks its SIMD path at run time), so the test skips itself
//! under CI. It is also profile-specific: a `--release` build differs in the
//! last digits of spectral flatness, contrast and the embedding. The reference
//! is written by the default `cargo test` profile, the one the gate runs.

use std::f64::consts::PI;
use std::path::PathBuf;

use ndarray::Array2;
use sonara::analyze;

/// Native rate of the signal; analysis resamples it to 22 050 Hz.
const NATIVE_SR: u32 = 44100;
const ANALYSIS_SR: u32 = 22050;
const BPM: f64 = 124.0;

/// xorshift64 noise in [-1, 1]: the same sequence on every platform and Rust version.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn at(sec: f64) -> usize {
    (sec * NATIVE_SR as f64) as usize
}

fn add_tone(y: &mut [f64], start: usize, len: usize, freq: f64, amp: f64, decay: f64) {
    for i in 0..len.min(y.len().saturating_sub(start)) {
        let t = i as f64 / NATIVE_SR as f64;
        y[start + i] += amp * (-t * decay).exp() * (2.0 * PI * freq * t).sin();
    }
}

fn add_noise_burst(y: &mut [f64], start: usize, len: usize, amp: f64, decay: f64, noise: &mut Noise) {
    let mut prev = 0.0;
    for i in 0..len.min(y.len().saturating_sub(start)) {
        let t = i as f64 / NATIVE_SR as f64;
        let x = noise.next();
        y[start + i] += amp * (-t * decay).exp() * (x - prev); // differenced: mostly highs
        prev = x;
    }
}

fn midi_hz(m: i32) -> f64 {
    440.0 * 2f64.powf((m - 69) as f64 / 12.0)
}

/// The test signal, 34 s stereo:
/// - 0-2 s silence (leading silence, loudness gating);
/// - 2-18 s chords and bass in A minor (Am-Dm-E-Am, one chord per bar) with
///   hats on the triplet grid (onsets at 0 and 2/3 of a beat);
/// - 18-34 s the same harmony with full 4/4 drums: kick on every beat, snare on
///   two and four, hats on eighths.
///
/// Music leans left, drums lean right. Peak normalized to 0.7.
fn signal() -> Array2<f32> {
    let n = at(34.0);
    let beat = 60.0 / BPM;
    let (start, drop) = (2.0, 18.0);
    let mut music = vec![0.0; n];
    let mut drums = vec![0.0; n];
    let mut noise = Noise(0x5EED_0001);

    let chords: [&[i32]; 4] = [&[57, 60, 64], &[62, 65, 69], &[64, 68, 71], &[57, 60, 64]];
    let mut bar = 0;
    while start + bar as f64 * 4.0 * beat < 34.0 {
        let s = at(start + bar as f64 * 4.0 * beat);
        let len = at(4.0 * beat);
        let notes = chords[bar % 4];
        for &m in notes {
            for h in 1..=4 {
                add_tone(&mut music, s, len, midi_hz(m) * h as f64, 0.08 / h as f64, 0.6);
            }
        }
        add_tone(&mut music, s, len, midi_hz(notes[0] - 24), 0.3, 1.5);
        bar += 1;
    }

    let mut b = 0;
    loop {
        let t = start + b as f64 * beat;
        if t >= 34.0 {
            break;
        }
        if t < drop {
            for third in [0.0, 2.0 / 3.0] {
                add_noise_burst(&mut drums, at(t + third * beat), at(0.04), 0.25, 120.0, &mut noise);
            }
        } else {
            add_tone(&mut drums, at(t), at(0.12), 55.0, 0.9, 35.0);
            if b % 2 == 1 {
                add_tone(&mut drums, at(t), at(0.1), 190.0, 0.3, 30.0);
                add_noise_burst(&mut drums, at(t), at(0.1), 0.35, 40.0, &mut noise);
            }
            for half in [0.0, 0.5] {
                add_noise_burst(&mut drums, at(t + half * beat), at(0.04), 0.25, 120.0, &mut noise);
            }
        }
        b += 1;
    }

    let left: Vec<f64> = music.iter().zip(&drums).map(|(m, d)| m + 0.3 * d).collect();
    let right: Vec<f64> = music.iter().zip(&drums).map(|(m, d)| 0.4 * m + d).collect();
    let peak = left.iter().chain(&right).fold(0.0f64, |a, v| a.max(v.abs()));
    Array2::from_shape_fn((2, n), |(c, i)| {
        ((if c == 0 { left[i] } else { right[i] }) * 0.7 / peak) as f32
    })
}

fn render() -> String {
    let channels = signal();
    let mut text = String::new();
    for (name, config) in [
        ("compact", analyze::compact()),
        ("playlist", analyze::playlist()),
        ("full", analyze::full()),
    ] {
        let r = analyze::analyze_channels(channels.view(), NATIVE_SR, ANALYSIS_SR, &config)
            .expect("analysis");
        text.push_str(&format!("== {name}\n{r:#?}\n"));
    }
    text
}

/// First differing lines, each with its mode and the top-level field it sits in.
fn differences(expected: &str, actual: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let (mut mode, mut field) = (String::new(), String::new());
    let mut got = actual.lines();
    for e in expected.lines() {
        let a = got.next();
        if let Some(m) = e.strip_prefix("== ") {
            mode = m.to_string();
        } else if e.starts_with("    ") && !e.starts_with("     ") {
            field = e.trim().split(':').next().unwrap_or("").to_string();
        }
        if a != Some(e) {
            out.push(format!(
                "{mode} / {field}: expected `{}`, got `{}`",
                e.trim(),
                a.unwrap_or("<end>").trim()
            ));
            if out.len() == limit {
                return out;
            }
        }
    }
    if got.next().is_some() {
        out.push("the result has more lines than the reference".into());
    }
    out
}

#[test]
fn analysis_values_unchanged() {
    if std::env::var_os("CI").is_some() {
        eprintln!("same_values: skipped under CI (the reference is machine-specific)");
        return;
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/reference_data/same_values.txt");
    let actual = render();
    if std::env::var_os("SONARA_BLESS").is_some() {
        std::fs::write(&path, &actual).expect("write reference");
        eprintln!("same_values: reference rewritten at {}", path.display());
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("no reference at {}; create it with SONARA_BLESS=1", path.display()));
    let diff = differences(&expected, &actual, 20);
    assert!(diff.is_empty(), "analysis values changed:\n{}", diff.join("\n"));
}
