//! Statistics of a per-frame series: the `_std`, `_delta_mean`, `_iqr`, `_p10` and `_p90`
//! fields, and the dynamic range of the per-frame RMS (the `dynamic_range` feature).

use ndarray::Array1;

use crate::types::Float;

// ---- Frame statistics (MIR_FEATURES group 1.2) ----
// Aggregates over every main-pass frame, the same frames the `_mean` fields use.
// Accumulated in f64 so long tracks do not lose precision in f32 sums.

/// Population standard deviation (ddof = 0); 0 for an empty series.
pub(crate) fn series_std(x: &[Float]) -> Float {
    if x.is_empty() {
        return 0.0;
    }
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt() as Float
}

/// Mean absolute difference between consecutive frames; 0 for under two frames.
pub(crate) fn series_delta_mean(x: &[Float]) -> Float {
    if x.len() < 2 {
        return 0.0;
    }
    let sum: f64 = x
        .windows(2)
        .map(|w| (w[1] as f64 - w[0] as f64).abs())
        .sum();
    (sum / (x.len() - 1) as f64) as Float
}

/// Ascending copy for [`sorted_quantile`].
pub(crate) fn sorted_series(x: &[Float]) -> Vec<Float> {
    let mut v = x.to_vec();
    v.sort_unstable_by(Float::total_cmp);
    v
}

/// Quantile `q` in `[0, 1]` of an ascending series, interpolating linearly
/// between order statistics (NumPy's default method); 0 for an empty series.
pub(crate) fn sorted_quantile(sorted: &[Float], q: f64) -> Float {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let lo_v = sorted[lo] as f64;
    (lo_v + (sorted[hi] as f64 - lo_v) * (pos - lo as f64)) as Float
}

/// Interquartile range (p75 - p25) of an ascending series.
pub(crate) fn sorted_iqr(sorted: &[Float]) -> Float {
    sorted_quantile(sorted, 0.75) - sorted_quantile(sorted, 0.25)
}

/// Frames that count for the flatness and contrast statistics: RMS above
/// zero and within 60 dB of the loudest frame (the non-silent rule of
/// `effects::split`, librosa's default `top_db`). Flatness and contrast are
/// undefined on silence (the floors make them 1.0 and 0.0 there) and read
/// the noise floor on near-silence.
pub(crate) fn sounding_frames(rms_frames: &Array1<Float>, n_frames: usize) -> Vec<usize> {
    let floor = rms_frames.iter().copied().fold(0.0_f32, Float::max) * 1e-3;
    (0..n_frames)
        .filter(|&t| rms_frames[t] > 0.0 && rms_frames[t] >= floor)
        .collect()
}

/// Dynamic range in dB: 20·log10 of the 95th over the 5th percentile of the frame RMS values
/// above 1e-10; 0 with ten such frames or fewer.
pub(crate) fn dynamic_range_db(rms_frames: &Array1<Float>) -> Float {
    let mut rms_nonzero: Vec<Float> = rms_frames.iter().copied().filter(|&v| v > 1e-10).collect();
    let n = rms_nonzero.len();
    if n > 10 {
        let i95 = n * 95 / 100;
        let i5 = n * 5 / 100;
        let (left, p95_ref, _) = rms_nonzero.select_nth_unstable_by(i95, Float::total_cmp);
        let p95 = *p95_ref;
        let (_, p5_ref, _) = left.select_nth_unstable_by(i5, Float::total_cmp);
        let p5 = *p5_ref;
        if p5 > 0.0 {
            20.0 * (p95 / p5).log10()
        } else {
            0.0
        }
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::augment::merge_feature_fields;
    use crate::feature::contrast::N_CONTRAST_BANDS;
    use crate::feature::mfcc::N_MFCC;
    use crate::analyze::test_support::*;
    use crate::analyze::*;

    // ---- Frame statistics (MIR_FEATURES group 1.2) ----

    #[test]
    fn test_frame_stat_helpers_match_numpy_definitions() {
        let x = [1.0, 2.0, 3.0, 4.0];
        assert!((series_std(&x) - 1.25_f32.sqrt()).abs() < 1e-6); // np.std, ddof=0
        assert!((series_delta_mean(&[1.0, 3.0, 2.0]) - 1.5).abs() < 1e-6);
        assert!((sorted_quantile(&x, 0.10) - 1.3).abs() < 1e-6); // np.quantile default
        assert!((sorted_quantile(&x, 0.90) - 3.7).abs() < 1e-6);
        assert!((sorted_iqr(&x) - 1.5).abs() < 1e-6);
        let ramp: Vec<Float> = (0..=10).map(|v| v as Float).collect();
        assert_eq!(sorted_quantile(&ramp, 0.10), 1.0);
        assert_eq!(sorted_quantile(&ramp, 0.90), 9.0);
        assert_eq!(sorted_series(&[3.0, 1.0, 2.0]), vec![1.0, 2.0, 3.0]);
        // Degenerate series stay finite.
        assert_eq!(series_std(&[]), 0.0);
        assert_eq!(series_std(&[5.0]), 0.0);
        assert_eq!(series_delta_mean(&[5.0]), 0.0);
        assert_eq!(sorted_quantile(&[], 0.5), 0.0);
    }

    #[test]
    fn test_frame_stats_follow_their_base_features() {
        let y = sine(440.0, 22050, 3.0);
        let c = analyze_signal(y.view(), 22050, &compact()).unwrap();
        for v in [c.rms_std, c.rms_delta_mean, c.rms_iqr, c.rms_p10, c.rms_p90] {
            assert!(v.is_some_and(Float::is_finite));
        }
        assert!(c.zero_crossing_rate_std.is_some());
        assert!(c.spectral_centroid_std.is_some() && c.spectral_centroid_iqr.is_some());
        assert!(c.spectral_bandwidth_std.is_none() && c.spectral_flatness_p10.is_none());
        assert!(c.mfcc_std.is_none() && c.chroma_delta_mean.is_none());
        assert!(c.spectral_contrast_std.is_none());

        let p = analyze_signal(y.view(), 22050, &playlist()).unwrap();
        assert_eq!(p.mfcc_std.as_ref().unwrap().len(), N_MFCC);
        assert_eq!(p.mfcc_delta_mean.as_ref().unwrap().len(), N_MFCC);
        assert_eq!(p.chroma_std.as_ref().unwrap().len(), 12);
        assert_eq!(p.chroma_delta_mean.as_ref().unwrap().len(), 12);
        assert_eq!(
            p.spectral_contrast_std.as_ref().unwrap().len(),
            N_CONTRAST_BANDS + 1
        );
        for v in [
            p.spectral_bandwidth_std,
            p.spectral_bandwidth_delta_mean,
            p.spectral_rolloff_std,
            p.spectral_flatness_std,
            p.spectral_flatness_iqr,
        ] {
            assert!(v.is_some_and(|v| v.is_finite() && v >= 0.0));
        }
        assert!(p.spectral_rolloff_p10.unwrap() <= p.spectral_rolloff_p90.unwrap());
        assert!(p.spectral_flatness_p10.unwrap() <= p.spectral_flatness_p90.unwrap());

        // A narrow request keeps only the named group's statistics.
        let narrow = AnalysisConfig {
            features: Some(["mfcc".to_string()].into_iter().collect()),
            ..Default::default()
        };
        let n = analyze_signal(y.view(), 22050, &narrow).unwrap();
        assert!(n.mfcc_std.is_some() && n.mfcc_delta_mean.is_some());
        assert!(n.chroma_std.is_none() && n.spectral_contrast_std.is_none());
        assert!(n.spectral_rolloff_p90.is_none() && n.spectral_flatness_iqr.is_none());
    }

    #[test]
    fn test_frame_stats_values_on_an_amplitude_step() {
        // 2 s at amplitude 0.1, then 2 s at 0.9: per-frame RMS takes two levels.
        let sr = 22050;
        let mut y = sine(440.0, sr, 4.0);
        let half = y.len() / 2;
        y.iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v *= if i < half { 0.1 } else { 0.9 });
        let r = analyze_signal(y.view(), sr, &compact()).unwrap();
        let (lo, hi) = (0.1 / 2.0_f32.sqrt(), 0.9 / 2.0_f32.sqrt());
        // Two equal groups: population std is half their gap.
        let std = r.rms_std.unwrap();
        assert!((std - (hi - lo) / 2.0).abs() < 0.03 * hi, "rms_std {std}");
        assert!(
            (r.rms_p10.unwrap() - lo).abs() < 0.05 * lo,
            "p10 {:?}",
            r.rms_p10
        );
        assert!(
            (r.rms_p90.unwrap() - hi).abs() < 0.05 * hi,
            "p90 {:?}",
            r.rms_p90
        );
        // One jump over ~170 frames: the mean change per hop stays small.
        assert!(
            r.rms_delta_mean.unwrap() < 0.02,
            "delta {:?}",
            r.rms_delta_mean
        );
        // The pitch never moves, so the centroid's core spread stays tight.
        assert!(
            r.spectral_centroid_iqr.unwrap() < 20.0,
            "{:?}",
            r.spectral_centroid_iqr
        );
    }

    #[test]
    fn test_augment_merge_moves_frame_stats_with_their_feature() {
        let y = sine(440.0, 22050, 2.0);
        let mut out = analyze_signal(y.view(), 22050, &compact()).unwrap();
        let fresh = analyze_signal(y.view(), 22050, &playlist()).unwrap();
        for name in [
            "mfcc",
            "chroma",
            "contrast",
            "rolloff",
            "flatness",
            "bandwidth",
        ] {
            merge_feature_fields(&mut out, &fresh, name);
        }
        assert_eq!(out.mfcc_std, fresh.mfcc_std);
        assert_eq!(out.mfcc_delta_mean, fresh.mfcc_delta_mean);
        assert_eq!(out.chroma_delta_mean, fresh.chroma_delta_mean);
        assert_eq!(out.spectral_contrast_std, fresh.spectral_contrast_std);
        assert_eq!(out.spectral_rolloff_p90, fresh.spectral_rolloff_p90);
        assert_eq!(out.spectral_flatness_iqr, fresh.spectral_flatness_iqr);
        assert_eq!(
            out.spectral_bandwidth_delta_mean,
            fresh.spectral_bandwidth_delta_mean
        );
    }
}
