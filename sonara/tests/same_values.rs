//! Same-values guard: one synthetic signal through compact, playlist and full;
//! every field of every result must match `tests/reference_data/same_values.txt`.
//! Text, integers and structure must be identical; a number may differ only by
//! at most `MAX_ULPS` float32 steps (see below), the rounding noise between CPUs.
//!
//! It does not judge correctness: any change of any value fails it, an
//! improvement as much as a regression. Accept an intended change by
//! rewriting the reference:
//!
//! ```text
//! $env:SONARA_BLESS=1; cargo test -p sonara --test same_values; Remove-Item Env:SONARA_BLESS
//! ```
//!
//! The reference is machine-specific: `sin`/`exp` come from the platform math
//! library and rustfft picks its SIMD path at run time. It is also profile-specific: a `--release` build differs in the
//! last digits of spectral flatness, contrast and the embedding. The reference
//! is written by the default `cargo test` profile, the one the gate runs.
//! Those platform differences stay within a few units in the last place of
//! float32, so the comparison tolerates `MAX_ULPS` steps and reports them; a real
//! change of a descriptor moves values by far more and still fails.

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

/// Largest tolerated distance between two printed numbers, in float32 steps.
/// Measured CPU-to-CPU noise of this signal is 1-2 steps.
const MAX_ULPS: i64 = 4;

/// Position of a float32 on the number line: adjacent floats differ by 1.
fn ulp_key(x: f32) -> i64 {
    let b = x.to_bits() as i32;
    if b < 0 { i32::MIN as i64 - b as i64 } else { b as i64 }
}

/// Splits a line into text and number tokens; a number starts at a digit (or a
/// minus before one) that does not continue an identifier.
fn tokens(line: &str) -> Vec<(bool, &str)> {
    let bytes = line.as_bytes();
    let (mut out, mut i, mut text_start) = (Vec::new(), 0, 0);
    while i < bytes.len() {
        let prev_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_' || bytes[i - 1] == b'.');
        let starts = bytes[i].is_ascii_digit() || (bytes[i] == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit));
        if starts && !prev_ident {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_digit() || matches!(bytes[j], b'.' | b'e' | b'E')
                    || (matches!(bytes[j], b'-' | b'+') && matches!(bytes[j - 1], b'e' | b'E')))
            {
                j += 1;
            }
            out.push((false, &line[text_start..i]));
            out.push((true, &line[i..j]));
            (i, text_start) = (j, j);
        } else {
            i += 1;
        }
    }
    out.push((false, &line[text_start..]));
    out
}

/// Largest float32 step distance between two lines that differ only in numbers;
/// `None` when text, structure or a non-numeric token differs.
fn max_ulps(expected: &str, actual: &str) -> Option<i64> {
    let (e, a) = (tokens(expected), tokens(actual));
    if e.len() != a.len() {
        return None;
    }
    let mut worst = 0;
    for ((en, et), (an, at)) in e.iter().zip(&a) {
        if en != an || (!en && et != at) {
            return None;
        }
        if *en && et != at {
            let (x, y) = (et.parse::<f32>().ok()?, at.parse::<f32>().ok()?);
            worst = worst.max((ulp_key(x) - ulp_key(y)).abs());
        }
    }
    Some(worst)
}

/// First differing lines, each with its mode and the top-level field it sits in,
/// and the number of lines that differ only within `MAX_ULPS`.
fn differences(expected: &str, actual: &str, limit: usize) -> (Vec<String>, usize) {
    let mut out = Vec::new();
    let mut tolerated = 0;
    let (mut mode, mut field) = (String::new(), String::new());
    let mut got = actual.lines();
    for e in expected.lines() {
        let a = got.next();
        if let Some(m) = e.strip_prefix("== ") {
            mode = m.to_string();
        } else if e.starts_with("    ") && !e.starts_with("     ") {
            field = e.trim().split(':').next().unwrap_or("").to_string();
        }
        if a != Some(e) && a.and_then(|a| max_ulps(e, a)).is_some_and(|u| u <= MAX_ULPS) {
            tolerated += 1;
        } else if a != Some(e) {
            out.push(format!(
                "{mode} / {field}: expected `{}`, got `{}`",
                e.trim(),
                a.unwrap_or("<end>").trim()
            ));
            if out.len() == limit {
                return (out, tolerated);
            }
        }
    }
    if got.next().is_some() {
        out.push("the result has more lines than the reference".into());
    }
    (out, tolerated)
}

#[test]
fn analysis_values_unchanged() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/reference_data/same_values.txt");
    let actual = render();
    if std::env::var_os("SONARA_BLESS").is_some() {
        std::fs::write(&path, &actual).expect("write reference");
        eprintln!("same_values: reference rewritten at {}", path.display());
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("no reference at {}; create it with SONARA_BLESS=1", path.display()));
    let (diff, tolerated) = differences(&expected, &actual, 20);
    if tolerated > 0 {
        eprintln!("same_values: {tolerated} line(s) differ within {MAX_ULPS} float32 steps (CPU rounding), accepted");
    }
    assert!(diff.is_empty(), "analysis values changed:\n{}", diff.join("\n"));
}

#[test]
fn tolerance_accepts_rounding_and_rejects_real_changes() {
    // CPU-to-CPU rounding seen between two machines: 1-2 float32 steps
    assert!(max_ulps("    bpm_confidence: 0.77407455,", "    bpm_confidence: 0.77407444,").is_some_and(|u| u <= MAX_ULPS));
    assert!(max_ulps("            0.24732111,", "            0.2473211,").is_some_and(|u| u <= MAX_ULPS));
    // a real change of a value, an integer or the text still fails
    assert!(max_ulps("    bpm: 124.045,", "    bpm: 124.046,").is_some_and(|u| u > MAX_ULPS));
    assert!(max_ulps("        sample_rate: 22050,", "        sample_rate: 22051,").is_some_and(|u| u > MAX_ULPS));
    assert!(max_ulps("        mode: Compact,", "        mode: Full,").is_none());
    // digits inside identifiers are text, not numbers
    assert_eq!(tokens("    f0_mean: 1.5,").iter().filter(|t| t.0).count(), 1);
}
