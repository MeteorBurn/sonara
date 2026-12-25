//! Leading and trailing silence from the per-frame RMS (the `silence` feature).

use crate::analyze::pipeline::N_FFT;
use crate::types::Float;

// ============================================================
// Silence offsets (opt-in)
// ============================================================

/// Leading/trailing silence duration (seconds) from per-frame RMS.
///
/// A frame counts as silent when its RMS is below `threshold_db` dBFS relative to
/// full scale (amplitude `10^(threshold_db/20)`; default -60 dBFS ≈ 0.001).
///
/// Hysteresis rule: leading silence ends at the first frame that *begins a
/// sustained run* of consecutive above-threshold frames that one short sound
/// cannot fill. Frames overlap, so a sound of up to one hop reaches
/// `N_FFT / hop_length + 1` of them; the run is one longer. A click surrounded
/// by silence does not terminate it. Trailing silence is the symmetric
/// quantity measured from the end.
///
/// Returns `(leading_sec, trailing_sec)`, each clamped to `[0, duration]`.
pub(crate) fn silence_offsets(
    rms: &[Float],
    sr: u32,
    hop_length: usize,
    threshold_db: Float,
) -> (Float, Float) {
    let n = rms.len();
    let sec_per_frame = hop_length as Float / sr as Float;
    if n == 0 {
        return (0.0, 0.0);
    }
    let thresh = 10.0_f32.powf(threshold_db / 20.0);
    let need = (N_FFT.div_ceil(hop_length) + 2).min(n);

    // Leading: first index that starts a sustained above-threshold run.
    let mut lead_frames = n; // all-silence fallback
    for i in 0..n {
        if rms[i] >= thresh {
            let end = (i + need).min(n);
            if (end - i) >= need && (i..end).all(|k| rms[k] >= thresh) {
                lead_frames = i;
                break;
            }
        }
    }

    // Trailing: last index that ends a sustained above-threshold run.
    let mut trail_frames = n; // all-silence fallback
    for i in (0..n).rev() {
        // A run ending at `i` needs `i + 1 >= need`; check it before `i + 1 - need`
        // so a loud frame near the start cannot underflow.
        if rms[i] >= thresh && i + 1 >= need && (i + 1 - need..=i).all(|k| rms[k] >= thresh) {
            trail_frames = n - 1 - i;
            break;
        }
    }

    let dur = n as Float * sec_per_frame;
    let lead = (lead_frames as Float * sec_per_frame).clamp(0.0, dur);
    let trail = (trail_frames as Float * sec_per_frame).clamp(0.0, dur);
    (lead, trail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use ndarray::Array1;
    use std::f32::consts::PI;

    const HOP: usize = 512;
    const SPF: Float = HOP as Float / SR as Float; // seconds per frame

    #[test]
    fn test_silence_offsets_leading_trailing() {
        // 65 silent frames, 100 loud, 97 silent → 1.5s lead, 2.25s trail (approx).
        let mut rms = vec![0.0_f32; 65];
        rms.extend(std::iter::repeat_n(0.5, 100));
        rms.extend(std::iter::repeat_n(0.0, 97));
        let (lead, trail) = silence_offsets(&rms, SR, HOP, -60.0);
        assert!(
            (lead - 65.0 * SPF).abs() < SPF,
            "lead {} vs {}",
            lead,
            65.0 * SPF
        );
        assert!(
            (trail - 97.0 * SPF).abs() < SPF,
            "trail {} vs {}",
            trail,
            97.0 * SPF
        );
        assert!((lead - 1.5).abs() < 2.0 * SPF);
        assert!((trail - 2.25).abs() < 2.0 * SPF);
    }

    #[test]
    fn test_silence_offsets_no_silence() {
        let rms = vec![0.5_f32; 200];
        let (lead, trail) = silence_offsets(&rms, SR, HOP, -60.0);
        assert_eq!(lead, 0.0);
        assert_eq!(trail, 0.0);
    }

    #[test]
    fn test_silence_offsets_all_silence() {
        let rms = vec![0.0_f32; 200];
        let dur = 200.0 * SPF;
        let (lead, trail) = silence_offsets(&rms, SR, HOP, -60.0);
        assert!(
            (lead - dur).abs() < 1e-4,
            "leading {} should ~= duration {}",
            lead,
            dur
        );
        assert!((trail - dur).abs() < 1e-4);
    }

    #[test]
    fn test_silence_offsets_click_hysteresis() {
        // 30 silent, a click as the overlapping frames see it, 26 silent, then 100
        // sustained loud, then silent.
        let mut rms = vec![0.0_f32; 30];
        rms.extend([0.02; 5]);
        rms.extend(std::iter::repeat_n(0.0, 26));
        rms.extend(std::iter::repeat_n(0.5, 100));
        rms.extend(std::iter::repeat_n(0.0, 20));
        let (lead, _trail) = silence_offsets(&rms, SR, HOP, -60.0);
        // Sustained audio starts at frame 61, not at the click (frame 30).
        assert!(
            (lead - 61.0 * SPF).abs() < SPF,
            "click should not end silence: lead {} expected ~{}",
            lead,
            61.0 * SPF
        );
    }

    #[test]
    fn test_silence_offsets_loud_first_frame_does_not_underflow() {
        // The trailing scan reached frame 0 and computed `0 + 1 - 3` before checking
        // that a run could end there: a debug build panicked.
        let rms = [0.9_f32, 0.0, 0.0, 0.0, 0.0];
        let (lead, trail) = silence_offsets(&rms, SR, HOP, -60.0);
        let dur = rms.len() as Float * SPF;
        assert_eq!((lead, trail), (dur, dur), "a lone click is not audio");
    }

    #[test]
    fn test_silence_pipeline_optin_and_bounds() {
        // Real pipeline: 1.5s leading + 2.25s trailing silence around a tone.
        let sr = SR;
        let lead_n = (1.5 * sr as Float) as usize;
        let trail_n = (2.25 * sr as Float) as usize;
        let mid_n = (3.0 * sr as Float) as usize;
        let mut y = Array1::<Float>::zeros(lead_n + mid_n + trail_n);
        for i in 0..mid_n {
            y[lead_n + i] = 0.5 * (2.0 * PI * 440.0 * i as Float / sr as Float).sin();
        }
        let r = analyze_signal(y.view(), sr, &feature_config(&["silence"])).unwrap();
        let lead = r.leading_silence_sec.unwrap();
        let trail = r.trailing_silence_sec.unwrap();
        assert!((lead - 1.5).abs() < 0.05, "lead {}", lead);
        assert!((trail - 2.25).abs() < 0.05, "trail {}", trail);
        assert!(lead >= 0.0 && lead <= r.duration_sec);
        assert!(trail >= 0.0 && trail <= r.duration_sec);
    }
}
