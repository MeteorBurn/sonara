//! The aggression components, harshness and tension: the sharpness (`feature/sharpness.rs`)
//! and the roughness (`feature/roughness.rs`) of the input's own mono mix, measured once per
//! input from `measure_channels` (`analyze/input.rs`), whatever the analysis rate.

use ndarray::{ArrayView2, Axis};

use crate::core::audio;
use crate::error::Result;
use crate::feature::roughness::{roughness_ecma, ROUGHNESS_SAMPLE_RATE};
use crate::feature::sharpness::sharpness_din;
use crate::types::Float;

/// Sound pressure level in dB at which every mix is played, whatever its own loudness: the
/// level of one loudspeaker for programme at -23 LUFS in EBU Tech 3343, clause 9. For a
/// single track it is an assumption.
const LISTENING_LEVEL_DB: f64 = 73.0;

/// Harshness and tension: the sharpness in acum and the roughness in asper of the mono mix of
/// `channels` (n_channels, n_samples) at `sr`, played at [`LISTENING_LEVEL_DB`]. Both are 0
/// when the mix has no integrated loudness: silence, or less than one 400 ms gating block.
pub(crate) fn aggression_sharpness_roughness(
    channels: ArrayView2<'_, Float>,
    sr: u32,
) -> Result<(Float, Float)> {
    let mono = audio::to_mono(channels);
    let loudness =
        crate::native_dynamics::ebur128_with(mono.view().insert_axis(Axis(0)), sr, false);
    let Some(lufs) = loudness.integrated_lufs else {
        return Ok((0.0, 0.0));
    };
    let gain_db = LISTENING_LEVEL_DB - f64::from(lufs);
    let pascals = (20e-6 * 10f64.powf(gain_db / 20.0)) as Float;
    let resampled = audio::resample(mono.view(), sr, ROUGHNESS_SAMPLE_RATE)?;
    drop(mono);
    let (mut pressure, _) = resampled.into_raw_vec_and_offset();
    pressure.iter_mut().for_each(|sample| *sample *= pascals);
    Ok((sharpness_din(&pressure)?, roughness_ecma(pressure)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::test_support::feature_config;
    use ndarray::Array1;

    fn aggression_fixture(sample_rate: u32) -> Array1<Float> {
        let duration = 10 * sample_rate as usize;
        Array1::from_iter((0..duration).map(|index| {
            let time = index as Float / sample_rate as Float;
            let carrier = (2.0 * std::f32::consts::PI * 180.0 * time).sin();
            let edge = (2.0 * std::f32::consts::PI * 2_900.0 * time).sin().signum();
            let pulse = if (time * 5.0).fract() < 0.12 {
                (2.0 * std::f32::consts::PI * 900.0 * time).sin()
            } else {
                0.0
            };
            0.28 * carrier + 0.08 * edge + 0.22 * pulse
        }))
    }

    #[test]
    fn sharpness_and_roughness_are_sample_rate_robust() {
        let measure = |signal: &Array1<Float>, sample_rate: u32| {
            aggression_sharpness_roughness(signal.view().insert_axis(Axis(0)), sample_rate).unwrap()
        };
        let signal = aggression_fixture(22_050);
        let (sharpness, roughness) = measure(&signal, 22_050);
        for sample_rate in [32_000, 44_100, 48_000] {
            let resampled = audio::resample(signal.view(), 22_050, sample_rate).unwrap();
            let actual = measure(&resampled, sample_rate);
            // Sharpness: the tolerance of DIN 45692, clause 6. Roughness: the acceptance
            // limit against the reference implementation.
            for (actual, expected, absolute) in
                [(actual.0, sharpness, 0.05), (actual.1, roughness, 0.01)]
            {
                assert!(
                    (actual - expected).abs() <= (0.05 * expected).max(absolute),
                    "{sample_rate} Hz: reference={expected}, actual={actual}"
                );
            }
        }
    }

    #[test]
    fn sharpness_and_roughness_of_silent_and_short_input() {
        let measure = |length: usize, amplitude: Float| {
            let tone = Array1::from_shape_fn(length, |index| {
                amplitude * (2.0 * std::f32::consts::PI * 440.0 * index as Float / 44_100.0).sin()
            });
            aggression_sharpness_roughness(tone.view().insert_axis(Axis(0)), 44_100).unwrap()
        };
        assert_eq!(measure(88_200, 0.0), (0.0, 0.0));
        // Below one 400 ms gating block (17 640 samples) the loudness is undefined.
        for length in [1, 500, 17_639] {
            assert_eq!(measure(length, 0.5), (0.0, 0.0), "{length}");
        }
        let (sharpness, roughness) = measure(17_640, 0.5);
        assert!(sharpness > 0.0 && sharpness.is_finite(), "{sharpness}");
        assert!(roughness >= 0.0 && roughness.is_finite(), "{roughness}");
    }

    #[test]
    fn aggression_changes_no_other_field() {
        for sample_rate in [22_050, 48_000] {
            let signal = aggression_fixture(sample_rate);
            let analyze = |features: &[&str]| {
                let config = feature_config(features);
                crate::analyze::analyze_signal(signal.view(), sample_rate, &config).unwrap()
            };
            let mut with_aggression = analyze(&["rms", "aggression"]);
            assert!(with_aggression.aggression_harshness.take().is_some());
            assert!(with_aggression.aggression_tension.take().is_some());
            assert_eq!(
                with_aggression.provenance.requested_features.take().as_deref(),
                Some(["aggression".to_owned(), "rms".to_owned()].as_slice())
            );
            let mut generic = analyze(&["rms"]);
            generic.provenance.requested_features = None;
            assert_eq!(with_aggression, generic, "{sample_rate}");
        }
    }
}
