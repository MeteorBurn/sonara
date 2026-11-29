//! Per-band mean and standard deviation of the log-mel matrix (the `mel_bands` feature).

use ndarray::Array2;

use crate::analyze::pipeline::MEL_TOP_DB;
use crate::feature::frame_stats::series_std;
use crate::types::Float;

/// Mel bands (group 4.1): per-band mean / std of the dB matrix over all
/// frames, plus the lowest value a cell can take: the `power_to_db` clamp
/// (loudest cell − top_db), or its −100 dB power floor when that is higher.
pub(crate) fn mel_bands(
    s_db: &Array2<Float>,
    n_frames: usize,
) -> (Option<Vec<Float>>, Option<Vec<Float>>, Option<Float>) {
    let mean: Vec<Float> = s_db
        .rows()
        .into_iter()
        .map(|row| (row.iter().map(|&v| v as f64).sum::<f64>() / n_frames as f64) as Float)
        .collect();
    let std: Vec<Float> = s_db
        .rows()
        .into_iter()
        .map(|row| series_std(row.as_slice().unwrap()))
        .collect();
    let peak = s_db.iter().copied().fold(Float::NEG_INFINITY, Float::max);
    (Some(mean), Some(std), Some((peak - MEL_TOP_DB).max(-100.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::augment::merge_feature_fields;
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use ndarray::Array1;
    use std::f32::consts::PI;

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
}
