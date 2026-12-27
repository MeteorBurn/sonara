//! Spectral texture of one frame: flux, crest, entropy and irregularity (the `spectral_texture` feature).

use crate::types::Float;

// ---- Spectral texture (MIR_FEATURES group 3.2), per-frame math in f64 ----

/// One frame of `spectral_texture` from its magnitudes and their sum
/// `sum` = Σ|X_k| (the fused pass's `cent_den`): the normalized spectrum
/// p_k = |X_k| / sum kept for the next frame's flux, the crest
/// max|X_k| / mean|X_k| and the entropy −Σ_{p_k>0} p_k ln p_k / ln(n_bins),
/// all in one pass. `None` for a silent frame (sum = 0).
pub(crate) struct TextureFrame {
    pub(crate) p: Vec<Float>,
    pub(crate) crest: f64,
    pub(crate) entropy: f64,
}

pub(crate) fn spectral_texture_frame(mag: &[Float], sum: Float) -> Option<TextureFrame> {
    if !(sum > 0.0) {
        return None;
    }
    let inv = 1.0 / sum;
    let (mut max, mut h) = (0.0_f32, 0.0_f64);
    let p: Vec<Float> = mag
        .iter()
        .map(|&m| {
            max = max.max(m);
            let v = m * inv;
            if v > 0.0 {
                h -= (v * v.ln()) as f64;
            }
            v
        })
        .collect();
    let n = mag.len() as f64;
    Some(TextureFrame {
        p,
        crest: max as f64 * n / sum as f64,
        entropy: h / n.ln(),
    })
}

/// Half-wave rectified L2 distance of two normalized spectra:
/// sqrt(Σ max(0, cur_k − prev_k)²).
pub(crate) fn spectral_texture_flux(prev: &[Float], cur: &[Float]) -> f64 {
    prev.iter()
        .zip(cur)
        .map(|(&a, &b)| ((b - a).max(0.0) as f64).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Jensen irregularity Σ(a_{i+1} − a_i)² / Σa_i² over peaks sorted by
/// frequency. `None` with fewer than 2 peaks or zero energy.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn spectral_texture_irregularity(freqs: &[Float], mags: &[Float]) -> Option<f64> {
    let mut peaks = Vec::with_capacity(freqs.len());
    spectral_texture_irregularity_with_scratch(freqs, mags, &mut peaks)
}

/// [`spectral_texture_irregularity`] reusing `peaks` as scratch across frames.
pub(crate) fn spectral_texture_irregularity_with_scratch(
    freqs: &[Float],
    mags: &[Float],
    peaks: &mut Vec<(Float, f64)>,
) -> Option<f64> {
    peaks.clear();
    peaks.extend(freqs.iter().zip(mags).map(|(&f, &a)| (f, a as f64)));
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let energy: f64 = peaks.iter().map(|p| p.1 * p.1).sum();
    if peaks.len() < 2 || !(energy > 0.0) {
        return None;
    }
    let diff: f64 = peaks.windows(2).map(|w| (w[1].1 - w[0].1).powi(2)).sum();
    Some(diff / energy)
}

/// Spectral texture (group 3.2): flux mean, crest, entropy, irregularity
/// means over defined frames, plus the population std of the flux.
pub(crate) fn spectral_texture_summary(
    wants_spectral_texture: bool,
    texture_sum: [f64; 4],
    texture_count: [usize; 4],
    flux_sq_sum: f64,
) -> ([Option<Float>; 4], Option<Float>) {
    let texture_means: [Option<Float>; 4] = std::array::from_fn(|i| {
        wants_spectral_texture.then(|| {
            if texture_count[i] > 0 {
                (texture_sum[i] / texture_count[i] as f64) as Float
            } else {
                0.0
            }
        })
    });
    let spectral_flux_std = wants_spectral_texture.then(|| {
        let n = texture_count[0] as f64;
        if n > 0.0 {
            let mean = texture_sum[0] / n;
            (flux_sq_sum / n - mean * mean).max(0.0).sqrt() as Float
        } else {
            0.0
        }
    });
    (texture_means, spectral_flux_std)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::augment::merge_feature_fields;
    use crate::analyze::pipeline::{analyze_signal_inner, FRAME_CHUNK};
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use crate::feature::zero_crossing::validated_zero_crossing_rate;
    use ndarray::Array1;
    use std::f32::consts::PI;

    // ---- Spectral texture (MIR_FEATURES group 3.2) ----

    fn spectral_texture_flux_of(prev: &[Float], cur: &[Float]) -> Option<f64> {
        let frame = |m: &[Float]| spectral_texture_frame(m, m.iter().sum());
        Some(spectral_texture_flux(&frame(prev)?.p, &frame(cur)?.p))
    }

    #[test]
    fn test_spectral_texture_flux() {
        let a = [0.0, 3.0, 1.0, 0.5];
        assert_eq!(spectral_texture_flux_of(&a, &a), Some(0.0));
        // All energy moves from bin 1 to bin 2: p_t[2] = 1, p_{t-1}[2] = 0.
        let f = spectral_texture_flux_of(&[0.0, 2.0, 0.0], &[0.0, 0.0, 5.0]).unwrap();
        assert!((f - 1.0).abs() < 1e-12, "{f}");
        // Loudness-invariant.
        let b = [1.0, 0.2, 4.0, 0.5];
        let b10: Vec<Float> = b.iter().map(|v| v * 10.0).collect();
        let (f1, f2) = (
            spectral_texture_flux_of(&a, &b).unwrap(),
            spectral_texture_flux_of(&a, &b10).unwrap(),
        );
        assert!((f1 - f2).abs() < 1e-7 && f1 > 0.0, "{f1} {f2}");
        assert_eq!(spectral_texture_flux_of(&[0.0; 4], &b), None);
        assert_eq!(spectral_texture_flux_of(&b, &[0.0; 4]), None);
    }

    #[test]
    fn test_spectral_texture_crest() {
        let crest = |m: &[Float]| spectral_texture_frame(m, m.iter().sum()).map(|f| f.crest);
        assert!((crest(&[2.0; 8]).unwrap() - 1.0).abs() < 1e-6);
        let mut one = [0.0; 16];
        one[5] = 3.0;
        assert!((crest(&one).unwrap() - 16.0).abs() < 1e-6);
        assert_eq!(crest(&[0.0; 8]), None);
    }

    #[test]
    fn test_spectral_texture_entropy() {
        let entropy = |m: &[Float]| spectral_texture_frame(m, m.iter().sum()).map(|f| f.entropy);
        assert!((entropy(&[0.7; 1025]).unwrap() - 1.0).abs() < 1e-5);
        let mut one = [0.0; 1025];
        one[9] = 2.0;
        assert_eq!(entropy(&one), Some(0.0));
        assert!(entropy(&[0.0; 1025]).is_none());
    }

    #[test]
    fn test_spectral_texture_irregularity() {
        let f = [100.0, 200.0, 300.0, 400.0];
        assert_eq!(spectral_texture_irregularity(&f, &[2.0; 4]), Some(0.0));
        // [1, 0, 1, 0]: 3 squared steps of 1 over energy 2.
        let r = spectral_texture_irregularity(&f, &[1.0, 0.0, 1.0, 0.0]).unwrap();
        assert!((r - 1.5).abs() < 1e-12, "{r}");
        // Unsorted input (magnitude order) is sorted by frequency first:
        // by frequency the amplitudes are [1, 2, 3] → (1 + 1) / 14.
        let r = spectral_texture_irregularity(&[300.0, 200.0, 100.0], &[3.0, 2.0, 1.0]).unwrap();
        assert!((r - 2.0 / 14.0).abs() < 1e-12, "{r}");
        assert_eq!(spectral_texture_irregularity(&[100.0], &[1.0]), None);
        assert_eq!(spectral_texture_irregularity(&[], &[]), None);
        assert_eq!(spectral_texture_irregularity(&f, &[0.0; 4]), None);
    }

    fn spectral_texture_fields(r: &TrackAnalysis) -> [Option<Float>; 5] {
        [
            r.spectral_flux_mean,
            r.spectral_flux_std,
            r.spectral_crest_mean,
            r.spectral_entropy_mean,
            r.spectral_irregularity_mean,
        ]
    }

    #[test]
    fn test_spectral_texture_presence_follows_requests() {
        let y = sine(440.0, 22050, 2.0);
        let c = analyze_signal(y.view(), 22050, &compact()).unwrap();
        assert_eq!(spectral_texture_fields(&c), [None; 5]);
        let p = analyze_signal(y.view(), 22050, &playlist()).unwrap();
        for v in spectral_texture_fields(&p) {
            assert!(v.is_some_and(Float::is_finite), "{v:?}");
        }
        let m = analyze_signal(y.view(), 22050, &feature_config(&["mfcc"])).unwrap();
        assert_eq!(spectral_texture_fields(&m), [None; 5]);
        let s = analyze_signal(y.view(), 22050, &feature_config(&["spectral_texture"])).unwrap();
        assert_eq!(spectral_texture_fields(&s), spectral_texture_fields(&p));
        // Silence: nothing defined, all 0.0.
        let z = Array1::<Float>::zeros(22050 * 2);
        let r = analyze_signal(z.view(), 22050, &playlist()).unwrap();
        assert_eq!(spectral_texture_fields(&r), [Some(0.0); 5]);
    }

    #[test]
    fn test_spectral_texture_chunking_is_bit_identical() {
        // ~6 s of a gliding, tremolo tone with a silent gap: ~260 frames.
        let sr = 22050;
        let y = Array1::from_shape_fn(sr as usize * 6, |i| {
            let t = i as Float / sr as Float;
            if (2.0..2.5).contains(&t) {
                return 0.0;
            }
            let f = 220.0 + 150.0 * t;
            (0.6 + 0.4 * (2.0 * PI * 3.0 * t).sin()) * (2.0 * PI * f * t).sin()
                + 0.3 * (2.0 * PI * 1250.0 * t).sin() * (t % 0.5)
        });
        let zcr = validated_zero_crossing_rate(y.view()).unwrap();
        let run = |config: &AnalysisConfig, chunk| {
            let measured = measured(&y, sr, config);
            analyze_signal_inner(
                y.view(),
                sr,
                config.needs_extended(),
                zcr,
                config,
                chunk,
                measured,
            )
            .unwrap()
        };
        let config = playlist();
        let whole = run(&config, usize::MAX);
        assert!(whole.spectral_flux_mean.is_some_and(|f| f > 0.0));
        // Every output, not just the texture fields, matches across chunkings.
        assert_eq!(run(&config, 7), whole);
        assert_eq!(run(&config, FRAME_CHUNK), whole);
        let only = feature_config(&["spectral_texture"]);
        assert_eq!(
            spectral_texture_fields(&run(&only, 1)),
            spectral_texture_fields(&whole)
        );
    }

    #[test]
    fn test_spectral_texture_augment_merge_moves_fields() {
        let y = sine(440.0, 22050, 2.0);
        let mut out = analyze_signal(y.view(), 22050, &compact()).unwrap();
        let fresh = analyze_signal(y.view(), 22050, &playlist()).unwrap();
        merge_feature_fields(&mut out, &fresh, "spectral_texture");
        assert_eq!(
            spectral_texture_fields(&out),
            spectral_texture_fields(&fresh)
        );
        assert!(out.spectral_crest_mean.is_some());
    }
}
