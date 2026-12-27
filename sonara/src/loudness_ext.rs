//! True peak and ReplayGain-style track gain, the two values the loudness
//! measurement in [`crate::native_dynamics`] builds on.
//!
//! - [`true_peak_db`] — true peak (dBTP) via 4x oversampling (BS.1770-4 Annex 2).
//! - [`replaygain_db`] — ReplayGain-style track gain to a -18 LUFS reference.

use std::sync::OnceLock;

use ndarray::{s, ArrayView1};

use crate::types::Float;

/// EBU R128 absolute gate (LUFS). Blocks quieter than this are treated as silence.
const ABS_GATE_LUFS: Float = -70.0;

/// Reference loudness for ReplayGain-style track gain, in LUFS.
///
/// -18 LUFS is a widely used replay-gain reference target for music playback.
pub const REPLAYGAIN_REFERENCE_LUFS: Float = -18.0;

// ============================================================
// ReplayGain-style track gain
// ============================================================

/// ReplayGain-style track gain in dB.
///
/// This is the gain a player should apply to bring the track to the
/// [`REPLAYGAIN_REFERENCE_LUFS`] (-18 LUFS) reference:
///
/// ```text
/// replaygain_db = REPLAYGAIN_REFERENCE_LUFS - integrated_loudness_lufs
///               = -18 - loudness_lufs
/// ```
///
/// A track measured at -9 LUFS (loud master) yields `-18 - (-9) = -9 dB`
/// (turn it down 9 dB); a quiet -24 LUFS track yields `+6 dB`. Pure arithmetic
/// on the already-computed integrated loudness — zero extra signal processing.
#[inline]
pub fn replaygain_db(loudness_lufs: Float) -> Float {
    REPLAYGAIN_REFERENCE_LUFS - loudness_lufs
}

// ============================================================
// True peak (dBTP)
// ============================================================

// 4x oversampling, windowed-sinc polyphase FIR interpolation.
//
// ITU-R BS.1770-4 Annex 2 specifies a >=4x oversampled peak measurement and
// gives a reference 48-tap polyphase coefficient table defined for 48 kHz. sonara
// works at arbitrary sample rates (22050 Hz by default), so instead of that
// fixed table we build an equivalent 4x interpolator on the fly: a 48-tap
// (12 taps/phase) sinc lowpass, Blackman-windowed, with each polyphase branch
// normalised to unity DC gain. Phase 0 reproduces the input samples exactly, so
// the oversampled peak is guaranteed >= the raw sample peak.
const TP_L: usize = 4; // oversampling factor
const TP_HALF: usize = 6; // taps-per-phase = 2 * TP_HALF = 12; total taps = TP_L * 12 = 48
const TP_TAPS: usize = 2 * TP_HALF; // taps per phase (12)
const TP_BLOCK: usize = 64; // interior output positions summed side by side

struct TruePeakTable {
    /// Polyphase filter taps indexed by `[phase][tap]` for contiguous phase access.
    proto: [[Float; TP_TAPS]; TP_L],
    /// Largest L1 gain of phases `1..TP_L` with `1e-5` rounding safety margin.
    gain: Float,
}

fn true_peak_table() -> &'static TruePeakTable {
    static TABLE: OnceLock<TruePeakTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Build the polyphase prototype: h[idx] = sinc((idx-center)/L) * blackman.
        let m = TP_L * TP_TAPS;
        let center = (TP_HALF * TP_L) as Float;
        let mut flat = [0.0 as Float; TP_L * TP_TAPS];
        for (idx, slot) in flat.iter_mut().enumerate() {
            let arg = (idx as Float - center) / TP_L as Float;
            *slot = sinc(arg) * blackman(idx, m);
        }
        // Normalise each polyphase branch (phase p = taps p, p+L, p+2L, ...) to unit
        // DC gain, so a constant / low-frequency input is reconstructed at gain 1.
        let mut proto = [[0.0 as Float; TP_TAPS]; TP_L];
        for (p, phase_taps) in proto.iter_mut().enumerate() {
            let mut s = 0.0 as Float;
            for t in 0..TP_TAPS {
                s += flat[t * TP_L + p];
            }
            if s.abs() > 1e-12 {
                for (t, dst) in phase_taps.iter_mut().enumerate() {
                    *dst = flat[t * TP_L + p] / s;
                }
            } else {
                for (t, dst) in phase_taps.iter_mut().enumerate() {
                    *dst = flat[t * TP_L + p];
                }
            }
        }
        // Largest gain of any phase. The 1e-5 margin exceeds all rounding in the sums
        // and in the bound itself (under 30 roundings of 2^-24 each).
        let gain = (1..TP_L)
            .map(|p| proto[p].iter().map(|h| h.abs()).sum::<Float>())
            .fold(0.0, Float::max)
            * (1.0 + 1e-5);
        TruePeakTable { proto, gain }
    })
}

#[inline]
fn eval_block_peak(span: &[Float], len: usize, table: &TruePeakTable, peak: &mut Float) {
    // The bound also covers every partial sum, so none can overflow in a skipped
    // block. A NaN sum never raises the peak, and an infinite sample has already
    // made it infinite. Underflow matters only far below the 1e-12 floor.
    if max_abs(span) * table.gain <= *peak {
        return;
    }
    for taps in &table.proto[1..] {
        let mut acc = [0.0 as Float; TP_BLOCK];
        for (t, &h) in taps.iter().enumerate() {
            for (a, &v) in acc[..len].iter_mut().zip(&span[TP_TAPS - 1 - t..]) {
                *a += h * v;
            }
        }
        *peak = peak.max(max_abs(&acc));
    }
}

#[inline]
fn sinc(x: Float) -> Float {
    if x.abs() < 1e-8 {
        1.0
    } else {
        let px = std::f32::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn blackman(i: usize, m: usize) -> Float {
    // Symmetric Blackman window over indices 0..m-1.
    let d = (m - 1) as Float;
    let a = 2.0 * std::f32::consts::PI * i as Float / d;
    0.42 - 0.5 * a.cos() + 0.08 * (2.0 * a).cos()
}

/// Largest |v| in `v`, ignoring NaN; 0 for an empty slice. Independent lanes
/// change nothing: a maximum does not depend on the order of comparison.
#[inline]
fn max_abs(v: &[Float]) -> Float {
    let mut lanes = [0.0 as Float; 8];
    for c in v.chunks(8) {
        for (m, x) in lanes.iter_mut().zip(c) {
            let a = x.abs();
            *m = if a > *m { a } else { *m };
        }
    }
    lanes.into_iter().fold(0.0, Float::max)
}

/// True peak of the signal in dBTP (decibels relative to full scale, true peak).
///
/// Computed via 4x oversampling per ITU-R BS.1770-4 Annex 2 (windowed-sinc
/// polyphase interpolation — see the module notes for why a windowed sinc is
/// used instead of the spec's 48 kHz-specific table). The returned value is
/// `20*log10(max |oversampled sample|)`; a full-scale sine is ~0 dBTP, half
/// scale ~-6.02 dBTP. Values above 0 dBTP indicate inter-sample overs that can
/// clip a downstream reconstruction filter / DAC.
///
/// Empty input returns [`ABS_GATE_LUFS`] as a finite floor (no peak to report).
pub fn true_peak_db(y: ArrayView1<Float>) -> Float {
    let n = y.len();
    if n == 0 {
        return ABS_GATE_LUFS;
    }

    let table = true_peak_table();
    let x_slice = y.as_slice();

    // Single pass over `y` computes both the raw sample peak (phase 0) and a
    // per-TP_BLOCK maximum envelope. Interior blocks whose overlapping chunks
    // already stay below `peak / gain` never touch `y` a second time, avoiding
    // both a second RAM pass and any full-channel copy on strided views.
    let n_chunks = n.div_ceil(TP_BLOCK);
    let mut chunk_max = Vec::with_capacity(n_chunks);
    let mut peak: Float = 0.0;
    if let Some(x) = x_slice {
        for chunk in x.chunks(TP_BLOCK) {
            let m = max_abs(chunk);
            chunk_max.push(m);
            if m > peak {
                peak = m;
            }
        }
    } else {
        let mut it = y.iter();
        for _ in 0..n_chunks {
            let mut m: Float = 0.0;
            for &v in it.by_ref().take(TP_BLOCK) {
                let a = v.abs();
                if a > m {
                    m = a;
                }
            }
            chunk_max.push(m);
            if m > peak {
                peak = m;
            }
        }
    }

    // Scan every inter-sample position. Phase 0 == raw samples (already in `peak`),
    // so only phases 1..L need reconstruction. The window centered on sample `i`
    // reads x[i+TP_HALF-t] for t in 0..TP_TAPS, i.e. x[i-(TP_HALF-1)..=i+TP_HALF].
    //
    // Interior samples (where that range is fully in-bounds) are summed in blocks
    // with no clamping; the few edge samples fall back to a clamped path.
    let lo_edge = TP_HALF.saturating_sub(1); // first fully-interior i
    let hi_edge = n.saturating_sub(TP_HALF); // one past last fully-interior i
    let ni = n as isize;

    // Interior fast path (no clamping). The sums of a block run side by side, each
    // adding its taps in the order t = 0..TP_TAPS.
    let mut strided_buf = [0.0 as Float; TP_BLOCK + TP_TAPS - 1];
    for start in (lo_edge..hi_edge).step_by(TP_BLOCK) {
        let len = TP_BLOCK.min(hi_edge - start);
        let span_start = start + TP_HALF + 1 - TP_TAPS;
        let span_end = start + TP_HALF + len;
        let k0 = span_start / TP_BLOCK;
        let k1 = (span_end - 1) / TP_BLOCK;
        let mut coarse_max = 0.0 as Float;
        for &m in &chunk_max[k0..=k1] {
            if m > coarse_max {
                coarse_max = m;
            }
        }
        if coarse_max * table.gain <= peak {
            continue;
        }
        if let Some(x) = x_slice {
            eval_block_peak(&x[span_start..span_end], len, table, &mut peak);
        } else {
            let span_len = span_end - span_start;
            for (dst, &v) in strided_buf[..span_len]
                .iter_mut()
                .zip(y.slice(s![span_start..span_end]))
            {
                *dst = v;
            }
            eval_block_peak(&strided_buf[..span_len], len, table, &mut peak);
        }
    }

    // Edge samples (clamped reflection at the boundaries).
    let edge_iter = (0..lo_edge.min(n)).chain(hi_edge.max(lo_edge)..n);
    for i in edge_iter {
        for taps in &table.proto[1..] {
            let mut acc = 0.0 as Float;
            for (t, &h) in taps.iter().enumerate() {
                let xi = i as isize + TP_HALF as isize - t as isize;
                let xc = xi.clamp(0, ni - 1) as usize;
                let sample = match x_slice {
                    Some(x) => x[xc],
                    None => y[xc],
                };
                acc += h * sample;
            }
            let a = acc.abs();
            if a > peak {
                peak = a;
            }
        }
    }

    if peak <= 1e-12 {
        ABS_GATE_LUFS
    } else {
        20.0 * peak.log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use std::f32::consts::PI;

    fn sine(freq: Float, sr: u32, dur: Float, amp: Float) -> Array1<Float> {
        let n = (sr as Float * dur) as usize;
        Array1::from_shape_fn(n, |i| {
            amp * (2.0 * PI * freq * i as Float / sr as Float).sin()
        })
    }

    #[test]
    fn test_true_peak_full_scale_sine() {
        // Full-scale 997 Hz sine -> ~0 dBTP.
        let y = sine(997.0, 48000, 1.0, 1.0);
        let tp = true_peak_db(y.view());
        assert!(tp.is_finite());
        assert!((tp - 0.0).abs() < 0.1, "expected ~0 dBTP, got {tp}");
    }

    #[test]
    fn test_true_peak_half_scale_sine() {
        // Half-scale -> ~-6.02 dBTP.
        let y = sine(997.0, 48000, 1.0, 0.5);
        let tp = true_peak_db(y.view());
        assert!(
            (tp - (-6.0206)).abs() < 0.1,
            "expected ~-6.02 dBTP, got {tp}"
        );
    }

    #[test]
    fn test_true_peak_intersample_over() {
        // A sine near fs/4 sampled so the raw samples straddle — but never land on —
        // the true crest. The oversampled true peak must exceed the raw sample peak.
        let sr = 48000u32;
        let f = sr as Float / 4.0; // fs/4
        let n = 4000usize;
        // Phase pi/4 -> samples at +/-sin(pi/4)=0.707 crests, true peak at 1.0.
        let phase = PI / 4.0;
        let y = Array1::from_shape_fn(n, |i| {
            (2.0 * PI * f * i as Float / sr as Float + phase).sin()
        });
        let sample_peak = y.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let sample_peak_db = 20.0 * sample_peak.log10();
        let tp = true_peak_db(y.view());
        assert!(
            tp > sample_peak_db + 0.5,
            "true peak {tp} should exceed sample peak {sample_peak_db} for inter-sample over"
        );
        // True crest is at 0 dBTP; interpolation should recover close to it.
        assert!(
            tp > -0.5 && tp < 0.2,
            "inter-sample true peak {tp} not near 0 dBTP"
        );
    }

    #[test]
    fn test_replaygain_formula() {
        // A loud master is turned down, a quiet track up.
        assert_eq!(replaygain_db(-9.0), -9.0);
        assert_eq!(replaygain_db(-24.0), 6.0);
    }

    #[test]
    fn test_silence_and_empty_are_finite() {
        let silence = Array1::<Float>::zeros(22050);
        assert!(true_peak_db(silence.view()).is_finite());
        let empty = Array1::<Float>::zeros(0);
        assert!(true_peak_db(empty.view()).is_finite());
    }

    #[test]
    fn test_true_peak_strided_matches_contiguous_bit_for_bit() {
        let sr = 44100u32;
        for n in [1usize, 5, 11, 64, 128, 4097] {
            let f = sr as Float / 4.0;
            let phase = PI / 4.0;
            let contig = Array1::from_shape_fn(n, |i| {
                let env = if i % 257 < 16 { 1.0 } else { 0.2 };
                env * (2.0 * PI * f * i as Float / sr as Float + phase).sin()
            });
            // Interleaved stereo layout (`stride == 2`) matching `analyze_file`.
            let mut interleaved = Vec::with_capacity(n * 2);
            for &v in &contig {
                interleaved.push(v);
                interleaved.push(-0.5 * v);
            }
            let inter_view = ndarray::ArrayView2::from_shape((n, 2), &interleaved)
                .unwrap()
                .reversed_axes();
            let strided_l = inter_view.row(0);
            assert!(strided_l.as_slice().is_none() || n <= 1);
            assert_eq!(
                true_peak_db(contig.view()).to_bits(),
                true_peak_db(strided_l).to_bits(),
                "mismatch at n={n} for stride=2 view"
            );

            // Reversed view (`stride == -1`).
            let rev_view = contig.slice(s![..;-1]);
            let rev_contig = Array1::from_iter(rev_view.iter().copied());
            assert_eq!(
                true_peak_db(rev_contig.view()).to_bits(),
                true_peak_db(rev_view).to_bits(),
                "mismatch at n={n} for reversed view"
            );
        }
    }
}
