//! Sharpness in acum: DIN 45692:2009, stationary method, over the specific loudness of
//! ISO 532-1:2017 (Zwicker), free field. Fills `sharpness`.
//!
//! The steps and the tables are ported from `phonometry` 4.1.0 (MIT, Copyright (c) 2026
//! Jose Manuel Requena Plens): `quality/sharpness.py`, `loudness/zwicker.py` and
//! `loudness/_zwicker_data.py`. The table and clause numbers below are those of ISO 532-1.
//!
//! One step differs. The mean square of a third-octave band is taken from the averaged power
//! spectrum of the signal times the power response of the band's filter, not from the filtered
//! signal. The ringing of the filters after the end of the signal is counted with it.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use num_complex::Complex;
use rayon::prelude::*;
use realfft::RealToComplex;

use crate::core::fft;
use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Window of the averaged spectrum at 48 kHz, 1.5 Hz per bin: the 25 Hz band is 6 Hz wide.
const WINDOW: usize = 32_768;
const HOP: usize = WINDOW / 2;
/// Reference intensity (20 uPa)^2 and the floor that keeps the logarithm finite.
const REFERENCE_INTENSITY: f64 = 4e-10;
const TINY_INTENSITY: f64 = 1e-12;
/// The lowest third-octave bands, grouped into three critical bands (25-80, 100-160 and
/// 200-250 Hz).
const LOW_BANDS: usize = 11;
/// DIN 45692 normalization k: the value at which `phonometry`'s realization of the clause 6
/// reference sound (noise from 920 to 1080 Hz at 60 dB) reads 1.00 acum. The standard allows
/// 0.105 <= k < 0.115.
const DIN_K: f64 = 0.107_938_080_9;

/// Gain of every third-octave filter, 25 Hz to 12.5 kHz (Table A.2).
const FILTER_GAINS: [f64; 28] = [
    4.30764e-11,
    8.5934e-11,
    1.71424e-10,
    3.41944e-10,
    6.82035e-10,
    1.36026e-09,
    2.71261e-09,
    5.4087e-09,
    1.07826e-08,
    2.1491e-08,
    4.28228e-08,
    8.54316e-08,
    1.70009e-07,
    3.38215e-07,
    6.7199e-07,
    1.33531e-06,
    2.65172e-06,
    5.25477e-06,
    1.0378e-05,
    2.0487e-05,
    4.05198e-05,
    7.97914e-05,
    0.000156511,
    0.000304954,
    0.000599157,
    0.00116544,
    0.00227488,
    0.00391006,
];

/// Deviations of a1 and a2 from -2 and 1 in the three sections of every filter
/// (Table A.2): a1, a2 of section 1, then of sections 2 and 3.
const FILTER_DELTAS: [[f64; 6]; 28] = [
    [
        -0.00067026,
        0.000659453,
        -0.000375071,
        0.000361926,
        -0.000306523,
        0.000297634,
    ],
    [
        -0.000847258,
        0.000830131,
        -0.000476448,
        0.000455616,
        -0.000388773,
        0.000374685,
    ],
    [
        -0.0010721,
        0.00104496,
        -0.000606567,
        0.000573553,
        -0.000494004,
        0.000471677,
    ],
    [
        -0.00135836,
        0.00131535,
        -0.000774327,
        0.000722007,
        -0.000629154,
        0.000593771,
    ],
    [
        -0.0017238,
        0.00165564,
        -0.00099178,
        0.000908866,
        -0.000803529,
        0.000747455,
    ],
    [
        -0.00219188,
        0.00208388,
        -0.00127545,
        0.00114406,
        -0.00102976,
        0.0009409,
    ],
    [
        -0.00279386,
        0.00262274,
        -0.00164828,
        0.00144006,
        -0.0013252,
        0.00118438,
    ],
    [
        -0.00357182,
        0.00330071,
        -0.00214252,
        0.00181258,
        -0.00171397,
        0.00149082,
    ],
    [
        -0.00458305,
        0.00415355,
        -0.00280413,
        0.00228135,
        -0.00223006,
        0.00187646,
    ],
    [
        -0.00590655,
        0.00522622,
        -0.00369947,
        0.00287118,
        -0.00292205,
        0.00236178,
    ],
    [
        -0.00765243,
        0.00657493,
        -0.0049254,
        0.00361318,
        -0.00386007,
        0.0029724,
    ],
    [
        -0.0100023,
        0.0082961,
        -0.00663788,
        0.00455999,
        -0.00515982,
        0.00375306,
    ],
    [
        -0.013123,
        0.010422,
        -0.00902274,
        0.00573132,
        -0.00694543,
        0.00471734,
    ],
    [
        -0.0173693,
        0.0130947,
        -0.0124176,
        0.00720526,
        -0.00946002,
        0.00593145,
    ],
    [
        -0.0231934, 0.0164308, -0.0173009, 0.00904761, -0.0130358, 0.00744926,
    ],
    [
        -0.0313292, 0.020637, -0.0244342, 0.0113731, -0.0182108, 0.00936778,
    ],
    [
        -0.0428261, 0.0259325, -0.0349619, 0.0143046, -0.0257855, 0.0117912,
    ],
    [
        -0.0591733, 0.0325054, -0.0506072, 0.0179513, -0.0369401, 0.0148094,
    ],
    [
        -0.0826348, 0.0405894, -0.0740348, 0.0224476, -0.0534977, 0.0185371,
    ],
    [
        -0.117018, 0.0508116, -0.109516, 0.0281387, -0.0785097, 0.0232872,
    ],
    [
        -0.167714, 0.0637872, -0.163378, 0.0353729, -0.116419, 0.0293723,
    ],
    [
        -0.242528, 0.0798576, -0.245161, 0.044337, -0.173972, 0.0370015,
    ],
    [
        -0.353142, 0.099633, -0.369163, 0.0553535, -0.261399, 0.0465428,
    ],
    [
        -0.516316, 0.124177, -0.555473, 0.0689403, -0.393998, 0.0586715,
    ],
    [
        -0.756635, 0.155023, -0.834281, 0.0858123, -0.594547, 0.074396,
    ],
    [-1.10165, 0.191713, -1.23939, 0.105243, -0.891666, 0.0940354],
    [-1.58477, 0.239049, -1.80505, 0.128794, -1.325, 0.121333],
    [-2.5063, 0.142308, -2.19464, 0.27647, -1.90231, 0.147304],
];

/// Level ranges RAP of the low-frequency correction, dB (Table A.3).
const LEVEL_RANGES: [f64; 8] = [45.0, 55.0, 65.0, 71.0, 80.0, 90.0, 100.0, 120.0];

/// Level reductions DLL of the eleven lowest bands in every range, dB (Table A.3).
const LEVEL_REDUCTIONS: [[f64; 11]; 8] = [
    [
        -32.0, -24.0, -16.0, -10.0, -5.0, 0.0, -7.0, -3.0, 0.0, -2.0, 0.0,
    ],
    [
        -29.0, -22.0, -15.0, -10.0, -4.0, 0.0, -7.0, -2.0, 0.0, -2.0, 0.0,
    ],
    [
        -27.0, -19.0, -14.0, -9.0, -4.0, 0.0, -6.0, -2.0, 0.0, -2.0, 0.0,
    ],
    [
        -25.0, -17.0, -12.0, -9.0, -3.0, 0.0, -5.0, -2.0, 0.0, -2.0, 0.0,
    ],
    [
        -23.0, -16.0, -11.0, -7.0, -3.0, 0.0, -4.0, -1.0, 0.0, -1.0, 0.0,
    ],
    [
        -20.0, -14.0, -10.0, -6.0, -3.0, 0.0, -4.0, -1.0, 0.0, -1.0, 0.0,
    ],
    [
        -18.0, -12.0, -9.0, -6.0, -2.0, 0.0, -3.0, -1.0, 0.0, -1.0, 0.0,
    ],
    [
        -15.0, -10.0, -8.0, -4.0, -2.0, 0.0, -3.0, -1.0, 0.0, -1.0, 0.0,
    ],
];

/// Free-field transmission a0, dB (Table A.4).
const EAR_TRANSMISSION: [f64; 20] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -1.6, -3.2, -5.4, -5.6, -4.0, -1.5,
    2.0, 5.0, 12.0,
];

/// Threshold in quiet LTQ, dB (Table A.6).
const THRESHOLD_IN_QUIET: [f64; 20] = [
    30.0, 18.0, 12.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    3.0, 3.0,
];

/// Third-octave to critical-band adaptation DCB, dB (Table A.7).
const BANDWIDTH_ADAPTATION: [f64; 20] = [
    -0.25, -0.6, -0.8, -0.8, -0.5, 0.0, 0.5, 1.1, 1.5, 1.7, 1.8, 1.8, 1.7, 1.6, 1.4, 1.2, 0.8, 0.5,
    0.0, -0.5,
];

/// Upper limits ZUP of the critical bands, Bark (Table A.8).
const BAND_LIMITS: [f64; 21] = [
    0.9, 1.8, 2.8, 3.5, 4.4, 5.4, 6.6, 7.9, 9.2, 10.6, 12.3, 13.8, 15.2, 16.7, 18.1, 19.3, 20.6,
    21.8, 22.7, 23.6, 24.0,
];

/// Specific-loudness ranges RNS of the upper slopes, sone/Bark (Table A.9).
const SLOPE_RANGES: [f64; 18] = [
    21.5, 18.0, 15.1, 11.5, 9.0, 6.1, 4.4, 3.1, 2.13, 1.36, 0.82, 0.42, 0.3, 0.22, 0.15, 0.1,
    0.035, 0.0,
];

/// Steepness USL of the upper slopes per range and critical band (Table A.9).
const SLOPES: [[f64; 8]; 18] = [
    [13.0, 8.2, 6.3, 5.5, 5.5, 5.5, 5.5, 5.5],
    [9.0, 7.5, 6.0, 5.1, 4.5, 4.5, 4.5, 4.5],
    [7.8, 6.7, 5.6, 4.9, 4.4, 3.9, 3.9, 3.9],
    [6.2, 5.4, 4.6, 4.0, 3.5, 3.2, 3.2, 3.2],
    [4.5, 3.8, 3.6, 3.2, 2.9, 2.7, 2.7, 2.7],
    [3.7, 3.0, 2.8, 2.35, 2.2, 2.2, 2.2, 2.2],
    [2.9, 2.3, 2.1, 1.9, 1.8, 1.7, 1.7, 1.7],
    [2.4, 1.7, 1.5, 1.35, 1.3, 1.3, 1.3, 1.3],
    [1.95, 1.45, 1.3, 1.15, 1.1, 1.1, 1.1, 1.1],
    [1.5, 1.2, 0.94, 0.86, 0.82, 0.82, 0.82, 0.82],
    [0.72, 0.67, 0.64, 0.63, 0.62, 0.62, 0.62, 0.62],
    [0.59, 0.53, 0.51, 0.5, 0.42, 0.42, 0.42, 0.42],
    [0.4, 0.33, 0.26, 0.24, 0.22, 0.22, 0.22, 0.22],
    [0.27, 0.21, 0.2, 0.18, 0.17, 0.17, 0.17, 0.17],
    [0.16, 0.15, 0.14, 0.12, 0.11, 0.11, 0.11, 0.11],
    [0.12, 0.11, 0.1, 0.08, 0.08, 0.08, 0.08, 0.08],
    [0.09, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06, 0.05],
    [0.06, 0.05, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02],
];

struct SharpnessTables {
    window: Vec<Float>,
    /// Power response `filter_power(band, omega)` for all 28 third-octave bands × `HOP + 1` bins.
    filter_power: Vec<[f64; HOP + 1]>,
    fft_plan: Arc<dyn RealToComplex<Float>>,
}

fn sharpness_tables() -> &'static SharpnessTables {
    static TABLES: OnceLock<SharpnessTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let window: Vec<Float> = (0..WINDOW)
            .map(|i| (PI * (i as f64 + 0.5) / WINDOW as f64).sin() as Float)
            .collect();
        let filter_power: Vec<[f64; HOP + 1]> = (0..28)
            .map(|band| {
                std::array::from_fn(|bin| {
                    let omega = 2.0 * PI * bin as f64 / WINDOW as f64;
                    filter_power(band, omega)
                })
            })
            .collect();
        let fft_plan = fft::plan_forward(WINDOW);
        SharpnessTables {
            window,
            filter_power,
            fft_plan,
        }
    })
}

/// Sharpness in acum of a sound pressure signal in pascals at 48 kHz; 0 when nothing is audible.
pub(crate) fn sharpness_din(pressure: &[Float]) -> Result<Float> {
    let tables = sharpness_tables();
    let levels = third_octave_levels(&mean_power_spectrum(pressure, tables)?, tables);
    Ok(sharpness_from_specific(&specific_loudness(&core_loudness(&levels))) as Float)
}

/// Mean square per FFT bin, one-sided. The squared sine windows add up to one at every sample.
fn mean_power_spectrum(pressure: &[Float], tables: &SharpnessTables) -> Result<Vec<f64>> {
    let mut power = vec![0.0_f64; HOP + 1];
    // The first window starts half a window before the signal, the last one ends after it.
    let windows = pressure.len().div_ceil(HOP) + 1;
    let fft_plan = &tables.fft_plan;
    let window = &tables.window;

    let compute_window =
        |(frame, spectrum, scratch): &mut (
            Vec<Float>,
            Vec<Complex<Float>>,
            Vec<Complex<Float>>,
        ),
         t: usize|
         -> Result<Vec<Float>> {
            // Window `t` maps `frame[i]` to `pressure[t * HOP + i - HOP]` when in bounds.
            let win_start = (t * HOP) as isize - HOP as isize;
            let lo = (-win_start).max(0) as usize;
            let hi = ((pressure.len() as isize - win_start).clamp(0, WINDOW as isize)) as usize;
            frame[..lo.min(WINDOW)].fill(0.0);
            if lo < hi {
                let src_start = (win_start + lo as isize) as usize;
                let src = &pressure[src_start..src_start + (hi - lo)];
                for ((out, &s), &w) in frame[lo..hi].iter_mut().zip(src).zip(&window[lo..hi]) {
                    *out = s * w;
                }
            }
            if hi < WINDOW {
                frame[hi..].fill(0.0);
            }
            fft_plan
                .process_with_scratch(frame, spectrum, scratch)
                .map_err(|e| SonaraError::Fft(e.to_string()))?;
            Ok(spectrum.iter().map(|bin| bin.norm_sqr()).collect())
        };

    // Bounded chunks cap intermediate per-window spectra (~2 MB per track) while
    // keeping strictly ascending `f64` accumulation order across windows.
    const WIN_CHUNK: usize = 32;
    let mut base = 0;
    while base < windows {
        let end = (base + WIN_CHUNK).min(windows);
        let chunk_powers: Vec<Vec<Float>> = (base..end)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![0.0 as Float; WINDOW],
                        vec![Complex::new(0.0 as Float, 0.0); HOP + 1],
                        fft_plan.make_scratch_vec(),
                    )
                },
                compute_window,
            )
            .collect::<Result<_>>()?;
        for win_pwr in chunk_powers {
            for (sum, p) in power.iter_mut().zip(win_pwr) {
                *sum += f64::from(p);
            }
        }
        base = end;
    }

    // Two sides of the spectrum, Parseval's 1/WINDOW, and the mean over the signal.
    let scale = 2.0 / (WINDOW as f64 * pressure.len().max(1) as f64);
    power.iter_mut().for_each(|p| *p *= scale);
    Ok(power)
}

/// Levels in dB of the 28 third-octave bands (Tables A.1 and A.2).
fn third_octave_levels(power: &[f64], tables: &SharpnessTables) -> [f64; 28] {
    std::array::from_fn(|band| {
        let mean_square: f64 = power
            .iter()
            .zip(&tables.filter_power[band])
            .map(|(&p, &fp)| p * fp)
            .sum();
        10.0 * ((mean_square + TINY_INTENSITY) / REFERENCE_INTENSITY).log10()
    })
}

/// Power response of a band filter. The numerators of Table A.1, (1 + z)^2, 1 - z^2 and
/// (1 - z)^2, multiply to (1 - z^2)^3, of magnitude (2 sin w)^3.
fn filter_power(band: usize, omega: f64) -> f64 {
    let (z1, z2) = (Complex::cis(-omega), Complex::cis(-2.0 * omega));
    let denominator: f64 = FILTER_DELTAS[band]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a1, a2]| (1.0 + z1 * (-2.0 - a1) + z2 * (1.0 - a2)).norm_sqr())
        .product();
    FILTER_GAINS[band].powi(2) * (2.0 * omega.sin()).powi(6) / denominator
}

/// Core loudness of the 20 critical bands and a closing zero (clause 5.4).
fn core_loudness(levels: &[f64; 28]) -> [f64; 21] {
    let intensity = |band: usize| {
        let level = levels[band];
        let range = LEVEL_RANGES
            .iter()
            .zip(&LEVEL_REDUCTIONS)
            .position(|(limit, reduction)| level <= limit - reduction[band])
            .unwrap_or(LEVEL_RANGES.len() - 1);
        10f64.powf((level + LEVEL_REDUCTIONS[range][band]) / 10.0)
    };
    let group = |bands: std::ops::Range<usize>| 10.0 * bands.map(intensity).sum::<f64>().log10();
    let low = [group(0..6), group(6..9), group(9..LOW_BANDS)];

    let mut core = [0.0; 21];
    for (band, &level) in low.iter().chain(&levels[LOW_BANDS..]).enumerate() {
        let level = level - EAR_TRANSMISSION[band];
        let threshold = THRESHOLD_IN_QUIET[band];
        if level > threshold {
            let excess = level - BANDWIDTH_ADAPTATION[band] - threshold;
            let loudness = 0.0635
                * 10f64.powf(0.025 * threshold)
                * ((0.75 + 0.25 * 10f64.powf(0.1 * excess)).powf(0.25) - 1.0);
            core[band] = loudness.max(0.0);
        }
    }
    core[0] *= (0.4 + 0.32 * core[0].powf(0.2)).min(1.0);
    core
}

/// Specific loudness in sone/Bark at 0.1, 0.2, ... 24.0 Bark: the core loudness with the
/// masking slopes towards higher bands (clause 5.5).
fn specific_loudness(core: &[f64; 21]) -> Vec<f64> {
    let mut specific = Vec::with_capacity(240);
    let last_range = SLOPE_RANGES.len() - 1;
    // The pattern's value and position at the end of the last segment, and the next sample.
    let (mut n1, mut z1, mut z) = (0.0, 0.0, 0.1);
    let mut range = 0;
    for (band, (&loudness, &limit)) in core.iter().zip(&BAND_LIMITS).enumerate() {
        let limit = limit + 0.0001;
        // The slope of the lower band masks this one until it falls to its loudness.
        while n1 > loudness {
            let steepness = SLOPES[range][band.saturating_sub(1).min(7)];
            let mut n2 = SLOPE_RANGES[range].max(loudness);
            let mut z2 = z1 + (n1 - n2) / steepness;
            let ends_band = z2 > limit;
            if ends_band {
                z2 = limit;
                n2 = n1 - (z2 - z1) * steepness;
            }
            while z <= z2 {
                specific.push(n1 - (z - z1) * steepness);
                z += 0.1;
            }
            while range < last_range && n2 <= SLOPE_RANGES[range] {
                range += 1;
            }
            (n1, z1) = (n2, z2);
            if ends_band {
                break;
            }
        }
        if z1 < limit {
            if n1 < loudness {
                range = SLOPE_RANGES
                    .iter()
                    .position(|&from| from < loudness)
                    .unwrap_or(last_range);
            }
            while z <= limit {
                specific.push(loudness);
                z += 0.1;
            }
            while range < last_range && loudness <= SLOPE_RANGES[range] {
                range += 1;
            }
            (n1, z1) = (loudness, limit);
        }
    }
    specific
}

/// DIN 45692, Formula (1): the weighted first moment of the specific loudness.
fn sharpness_from_specific(specific: &[f64]) -> f64 {
    let total: f64 = specific.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let moment: f64 = specific
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let z = (i + 1) as f64 * 0.1;
            let weight = if z > 15.8 {
                0.15 * (0.42 * (z - 15.8)).exp() + 0.85
            } else {
                1.0
            };
            n * weight * z
        })
        .sum();
    DIN_K * moment / total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DIN 45692, clause 6: noise from 920 to 1080 Hz at 60 dB is 1 acum, within 5 %.
    #[test]
    fn reference_noise_is_one_acum() {
        let mut seed = 45_692_u32;
        let tones: Vec<(f64, f64)> = (0..=320)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (
                    920.0 + 0.5 * f64::from(i),
                    f64::from(seed) / f64::from(u32::MAX),
                )
            })
            .collect();
        let rms = 20e-6 * 10f64.powf(60.0 / 20.0);
        let amplitude = rms * (2.0 / tones.len() as f64).sqrt();
        let noise: Vec<Float> = (0..4 * 48_000)
            .map(|n| {
                let time = f64::from(n) / 48_000.0;
                let sum: f64 = tones
                    .iter()
                    .map(|(frequency, phase)| (2.0 * PI * (frequency * time + phase)).sin())
                    .sum();
                (amplitude * sum) as Float
            })
            .collect();
        let sharpness = sharpness_din(&noise).unwrap();
        assert!((sharpness - 1.0).abs() <= 0.05, "{sharpness} acum");

        // Every sample counts: silence before the same noise leaves its sharpness.
        let mut late = vec![0.0; HOP];
        late.extend(&noise[..HOP - 1]);
        let sharpness = sharpness_din(&late).unwrap();
        assert!((sharpness - 1.0).abs() <= 0.1, "{sharpness} acum at the end");
    }
}
