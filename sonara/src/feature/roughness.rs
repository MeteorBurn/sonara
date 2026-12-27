//! Roughness in asper: ECMA-418-2:2025 (4th edition), clause 7, free field, without the
//! optional entropy weighting of 7.1.6. Fills `roughness`.
//!
//! The steps are ported from `phonometry` 4.1.0 (MIT, Copyright (c) 2026 Jose Manuel Requena
//! Plens): `quality/_roughness_ecma.py` and `loudness/ecma.py`. The constants and tables are
//! those of the standard; the formula and table numbers below are its own.
//!
//! The front end differs in two steps, for speed. The ear and auditory filters are applied to
//! the spectrum of every block with enough history before it, and the band spectrum is folded
//! so that its inverse transform is the analytic signal at every 32nd sample. The RMS of the
//! half-wave rectified band (Formulae 21 and 22) is taken as the RMS of the band, which is the
//! same for a band whose waveform is symmetric.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use num_complex::Complex;
use rayon::prelude::*;
use realfft::RealToComplex;
use rustfft::{Fft, FftPlanner};

use crate::core::fft;
use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Sample rate the standard is defined at (5.1.1).
pub(crate) const ROUGHNESS_SAMPLE_RATE: u32 = 48_000;
const RATE: f64 = ROUGHNESS_SAMPLE_RATE as f64;
/// Block and hop (7.1.1).
const BLOCK: usize = 16_384;
const HOP: usize = 4_096;
/// Samples before the block from which the filters settle: the slowest auditory filter decays
/// by 100 dB in 1800 samples.
const HISTORY: usize = 4_096;
const FRAME: usize = HISTORY + BLOCK;
/// Downsampling of the envelopes (7.1.2).
const DECIMATION: usize = 32;
const FOLDED: usize = FRAME / DECIMATION;
const ENVELOPE: usize = BLOCK / DECIMATION;
/// Modulation-rate bins and their spacing in Hz (Formula 76).
const RATES: usize = ENVELOPE / 2 + 1;
const RATE_STEP: f64 = RATE / BLOCK as f64;
/// Critical bands, half a Bark_HMS apart (5.1.4).
const BANDS: usize = 53;
const BAND_STEP: f64 = 0.5;
/// Bins where a band's response is below this share of its peak (-100 dB) are left out.
const GAIN_FLOOR: f64 = 1e-5;
/// Rate of the time-dependent roughness (7.1.7).
const OUTPUT_RATE: f64 = 50.0;
/// Values of the time-dependent roughness dropped while the filters settle (7.1.10).
const SETTLING: usize = 16;
/// Calibration factor (Formula 104).
const C_R: f64 = 0.0180685;
const EPSILON: f64 = 1e-12;

/// Level thresholds in dB and exponents of the compressive nonlinearity (Table 2).
const COMPRESSION: [(f64, f64); 8] = [
    (15.0, 0.6602),
    (25.0, 0.0864),
    (35.0, 0.6384),
    (45.0, 0.0328),
    (55.0, 0.4068),
    (65.0, 0.2082),
    (75.0, 0.3994),
    (85.0, 0.6434),
];

/// Outer and middle/inner ear filter, free field: b0, b1, b2, a1, a2 of eight sections
/// (Table 1).
const EAR_FILTER: [[f64; 5]; 8] = [
    [1.015896, -1.925299, 0.922118, -1.925299, 0.938014],
    [0.958943, -1.806088, 0.876439, -1.806088, 0.835382],
    [0.961372, -1.763632, 0.821788, -1.763632, 0.78316],
    [2.225804, -1.43465, -0.498204, -1.43465, 0.727599],
    [0.471735, -0.366092, 0.244145, -0.366092, -0.28412],
    [0.115267, 0.0, -0.115267, -1.796003, 0.805838],
    [0.988029, -1.912434, 0.926132, -1.912434, 0.914161],
    [1.952238, 0.16232, -0.667994, 0.16232, 0.284244],
];

/// Specific loudness threshold in quiet LTQ(z) (Table 3).
const THRESHOLD_IN_QUIET: [f64; 53] = [
    0.331, 0.1625, 0.1051, 0.0757, 0.0576, 0.0453, 0.0365, 0.0298, 0.0247, 0.0207, 0.0176, 0.0151,
    0.0131, 0.0115, 0.0103, 0.0093, 0.0086, 0.0081, 0.0077, 0.0074, 0.0073, 0.0072, 0.0071, 0.0072,
    0.0073, 0.0074, 0.0076, 0.0079, 0.0082, 0.0086, 0.0092, 0.01, 0.0109, 0.0122, 0.0138, 0.0157,
    0.0172, 0.018, 0.018, 0.0177, 0.0176, 0.0177, 0.0182, 0.019, 0.0202, 0.0217, 0.0237, 0.0263,
    0.0296, 0.0339, 0.0398, 0.0485, 0.0622,
];

/// Bias E(theta) of the quadratic peak fit, Hz (Table 10).
const RATE_BIAS: [f64; 34] = [
    0.0, 0.0457, 0.0907, 0.1346, 0.1765, 0.2157, 0.2515, 0.2828, 0.3084, 0.3269, 0.3364, 0.3348,
    0.3188, 0.2844, 0.2259, 0.1351, 0.0, -0.1351, -0.2259, -0.2844, -0.3188, -0.3348, -0.3364,
    -0.3269, -0.3084, -0.2828, -0.2515, -0.2157, -0.1765, -0.1346, -0.0907, -0.0457, 0.0, 0.0,
];

/// One value per critical band.
type Bands = [f64; BANDS];
/// Modulation rate in Hz and amplitude of a peak of the envelope spectrum.
type Peak = (f64, f64);

struct Band {
    /// First FFT bin of the gains, a multiple of `FOLDED`.
    first_bin: usize,
    /// Response from the sound pressure to the analytic band signal, in whole folds. The
    /// parts lie apart, as those of the spectrum they multiply, so that the loop vectorizes.
    gains_re: Vec<Float>,
    gains_im: Vec<Float>,
    /// Threshold in quiet.
    threshold: f64,
    /// Modulation rate of the weighting's maximum (Formula 86).
    peak_rate: f64,
    /// Formula 84.
    scale: f64,
    /// q2 of the high and of the low modulation rates (Formulae 87 and 96).
    q2_high: f64,
    q2_low: f64,
}

/// Precomputed `(threshold_pa, (exponent - previous) / 1.5)` for [`basis_loudness`].
struct CompressionStage {
    threshold_pa: f64,
    exp_delta: f64,
}

struct Tables {
    bands: Vec<Band>,
    inverse: Arc<dyn Fft<Float>>,
    forward_frame: Arc<dyn RealToComplex<Float>>,
    forward_envelope: Arc<dyn RealToComplex<Float>>,
    window: Vec<Float>,
    fade_in: [Float; 240],
    compression: [CompressionStage; 8],
    noise_exp: [f64; RATES],
}

struct Scratch {
    frame: Vec<Float>,
    spectrum: Vec<Complex<Float>>,
    frame_fft_scratch: Vec<Complex<Float>>,
    spectrum_re: Vec<Float>,
    spectrum_im: Vec<Float>,
    folded_re: Vec<Float>,
    folded_im: Vec<Float>,
    folded: Vec<Complex<Float>>,
    fft: Vec<Complex<Float>>,
    envelope: Vec<Float>,
    envelope_spectrum: Vec<Complex<Float>>,
    envelope_fft_scratch: Vec<Complex<Float>>,
    /// Envelope power spectra per band, and their means over neighbouring bands.
    power: Vec<[f64; RATES]>,
    averaged: Vec<[f64; RATES]>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut previous = 1.0;
        let compression = COMPRESSION.map(|(level, exponent)| {
            let stage = CompressionStage {
                threshold_pa: 20e-6 * 10f64.powf(level / 20.0),
                exp_delta: (exponent - previous) / 1.5,
            };
            previous = exponent;
            stage
        });
        let fade_in = std::array::from_fn(|n| (0.5 - 0.5 * (PI * n as f64 / 240.0).cos()) as Float);
        let noise_exp =
            std::array::from_fn(|k| (0.1891 * (0.0120 * k as f64).exp()).min(1.0));
        Tables {
            bands: (0..BANDS).map(band_table).collect(),
            inverse: FftPlanner::new().plan_fft_inverse(FOLDED),
            forward_frame: fft::plan_forward(FRAME),
            forward_envelope: fft::plan_forward(ENVELOPE),
            // Footnote 29.
            window: (0..ENVELOPE)
                .map(|n| {
                    let phase = 2.0 * PI * n as f64 / ENVELOPE as f64;
                    ((0.5 - 0.5 * phase.cos()) / 0.375_f64.sqrt()) as Float
                })
                .collect(),
            fade_in,
            compression,
            noise_exp,
        }
    })
}

fn band_table(index: usize) -> Band {
    // Formulae 9 and 10.
    let (width_0, c) = (81.9289, 0.1618);
    let center = width_0 / c * (c * BAND_STEP * (index + 1) as f64).sinh();
    let width = f64::hypot(width_0, c * center);
    // Formula 8 at order 5: C(8, 4) / 2^9.
    let d = (-1.0 / (RATE * 70.0 / 512.0 / width)).exp();
    let norm = (1.0 - d).powi(5) / (d + 11.0 * d.powi(2) + 11.0 * d.powi(3) + d.powi(4));
    // Formulae 14 and 15: the low-pass filter the band-pass is modulated from.
    let low_pass = |omega: f64| {
        let z = d * Complex::cis(-omega);
        norm * z * (1.0 + z * (11.0 + z * (11.0 + z))) / (1.0 - z).powi(5)
    };
    // The band is twice the real part of the complex filter's output, so its analytic signal
    // holds the response at positive frequencies and the mirrored one at negative.
    let response: Vec<Complex<f64>> = (0..FRAME / 2)
        .map(|bin| {
            let omega = 2.0 * PI * bin as f64 / FRAME as f64;
            let shift = 2.0 * PI * center / RATE;
            2.0 * ear_response(omega) * (low_pass(omega - shift) + low_pass(omega + shift))
                / FRAME as f64
        })
        .collect();
    let floor = GAIN_FLOOR * response.iter().map(|g| g.norm()).fold(0.0, f64::max);
    let audible = |g: &Complex<f64>| g.norm() >= floor;
    let first = response.iter().position(audible).unwrap_or(0);
    let end = response
        .iter()
        .rposition(audible)
        .map_or(0, |last| last + 1);
    let first_bin = first / FOLDED * FOLDED;
    let (gains_re, gains_im) = response[first_bin..end.next_multiple_of(FOLDED)]
        .iter()
        .map(|g| (g.re as Float, g.im as Float))
        .unzip();

    let khz = center / 1000.0;
    let (r1, r2) = if khz < 1.0 {
        (0.3560, 0.8049)
    } else {
        (0.8024, 0.9333)
    };
    Band {
        first_bin,
        gains_re,
        gains_im,
        threshold: THRESHOLD_IN_QUIET[index],
        peak_rate: 72.6937 * (1.0 - 1.1739 * (-5.4583 * khz).exp()),
        scale: 1.0 / (1.0 + r1 * khz.log2().abs().powf(r2)),
        q2_high: 0.2471 + 0.0129 * (khz.log2() + 3.4253).max(0.0).powi(2),
        q2_low: 1.0967 - 0.0640 * khz.log2(),
    }
}

/// Formula 4.
fn ear_response(omega: f64) -> Complex<f64> {
    let (z1, z2) = (Complex::cis(-omega), Complex::cis(-2.0 * omega));
    EAR_FILTER
        .iter()
        .map(|[b0, b1, b2, a1, a2]| (b0 + z1 * b1 + z2 * b2) / (1.0 + z1 * a1 + z2 * a2))
        .product()
}

/// Roughness R in asper (7.1.10) of a sound pressure signal in pascals at 48 kHz. 0 for a
/// signal without two blocks to interpolate between.
pub(crate) fn roughness_ecma(pressure: &[Float]) -> Result<Float> {
    // The zeros the standard puts before the signal are one block long, so the blocks end at
    // sample 0, at every hop and, last, at the end of the signal (5.1.5.2).
    let mut ends: Vec<usize> = (0..=pressure.len()).step_by(HOP).collect();
    if !pressure.len().is_multiple_of(HOP) {
        ends.push(pressure.len());
    }
    if ends.len() < 2 {
        return Ok(0.0);
    }
    let tables = tables();
    let amplitudes = ends
        .par_iter()
        .map_init(
            || Scratch {
                frame: vec![0.0; FRAME],
                spectrum: vec![Complex::default(); FRAME / 2 + 1],
                frame_fft_scratch: tables.forward_frame.make_scratch_vec(),
                spectrum_re: vec![0.0; FRAME / 2],
                spectrum_im: vec![0.0; FRAME / 2],
                folded_re: vec![0.0; FOLDED],
                folded_im: vec![0.0; FOLDED],
                folded: vec![Complex::default(); FOLDED],
                fft: vec![Complex::default(); tables.inverse.get_inplace_scratch_len()],
                envelope: vec![0.0; ENVELOPE],
                envelope_spectrum: vec![Complex::default(); RATES],
                envelope_fft_scratch: tables.forward_envelope.make_scratch_vec(),
                power: vec![[0.0; RATES]; BANDS],
                averaged: vec![[0.0; RATES]; BANDS],
            },
            |scratch, &end| {
                let start = end.saturating_sub(FRAME);
                block_amplitudes(tables, scratch, &pressure[start..end], start)
            },
        )
        .collect::<Result<Vec<Bands>>>()?;
    let times: Vec<f64> = ends.iter().map(|&end| end as f64 / RATE).collect();
    Ok(single_value(time_dependent_roughness(&times, &amplitudes)) as Float)
}

/// The bins in runs that fold onto each other.
fn folds(values: &[Float]) -> &[[Float; FOLDED]] {
    values.as_chunks().0
}

/// Uncalibrated specific roughness A(l, z) of the block that ends with `samples`, which reach
/// back up to `FRAME`; what is missing is the silence before the signal.
fn block_amplitudes(
    tables: &Tables,
    scratch: &mut Scratch,
    samples: &[Float],
    start: usize,
) -> Result<Bands> {
    let mut amplitudes = [0.0; BANDS];
    let silence = FRAME - samples.len();
    scratch.frame[..silence].fill(0.0);
    scratch.frame[silence..].copy_from_slice(samples);
    // Fade-in over the first 5 ms (240 samples, Formula 1), applied only to blocks
    // overlapping sample 0..240 so the caller's pressure slice stays immutable.
    if start < tables.fade_in.len() {
        let fade_len = (tables.fade_in.len() - start).min(samples.len());
        for (dst, &fade) in scratch.frame[silence..silence + fade_len]
            .iter_mut()
            .zip(&tables.fade_in[start..start + fade_len])
        {
            *dst *= fade;
        }
    }
    tables
        .forward_frame
        .process_with_scratch(
            &mut scratch.frame,
            &mut scratch.spectrum,
            &mut scratch.frame_fft_scratch,
        )
        .map_err(|e| SonaraError::Fft(e.to_string()))?;
    for ((re, im), bin) in scratch
        .spectrum_re
        .iter_mut()
        .zip(&mut scratch.spectrum_im)
        .zip(&scratch.spectrum)
    {
        (*re, *im) = (bin.re, bin.im);
    }

    let mut loudness = [0.0; BANDS];
    let mut energy = [0.0; BANDS];
    for (z, band) in tables.bands.iter().enumerate() {
        let (sum_re, sum_im) = (&mut scratch.folded_re, &mut scratch.folded_im);
        sum_re.fill(0.0);
        sum_im.fill(0.0);
        for (((gain_re, gain_im), bin_re), bin_im) in folds(&band.gains_re)
            .iter()
            .zip(folds(&band.gains_im))
            .zip(folds(&scratch.spectrum_re[band.first_bin..]))
            .zip(folds(&scratch.spectrum_im[band.first_bin..]))
        {
            for i in 0..FOLDED {
                sum_re[i] += gain_re[i] * bin_re[i] - gain_im[i] * bin_im[i];
                sum_im[i] += gain_re[i] * bin_im[i] + gain_im[i] * bin_re[i];
            }
        }
        for ((out, &re), &im) in scratch.folded.iter_mut().zip(&*sum_re).zip(&*sum_im) {
            *out = Complex::new(re, im);
        }
        tables
            .inverse
            .process_with_scratch(&mut scratch.folded, &mut scratch.fft);
        // Formulae 65 and 67. The band's mean square is half that of its envelope.
        let mut square_sum = 0.0;
        for ((out, value), &window) in scratch
            .envelope
            .iter_mut()
            .zip(&scratch.folded[HISTORY / DECIMATION..])
            .zip(&tables.window)
        {
            let square = value.norm_sqr();
            square_sum += f64::from(square);
            *out = square.sqrt() * window;
            energy[z] += f64::from(*out * *out);
        }
        loudness[z] = basis_loudness(
            (square_sum / (2 * ENVELOPE) as f64).sqrt(),
            band.threshold,
            &tables.compression,
        );
        if loudness[z] == 0.0 {
            scratch.power[z].fill(0.0);
            continue;
        }
        tables
            .forward_envelope
            .process_with_scratch(
                &mut scratch.envelope,
                &mut scratch.envelope_spectrum,
                &mut scratch.envelope_fft_scratch,
            )
            .map_err(|e| SonaraError::Fft(e.to_string()))?;
        for (out, bin) in scratch.power[z].iter_mut().zip(&scratch.envelope_spectrum) {
            *out = f64::from(bin.norm_sqr());
        }
    }
    let loudest = loudness.iter().copied().fold(0.0, f64::max);
    if loudest == 0.0 {
        return Ok(amplitudes);
    }
    // Formula 66.
    for (z, power) in scratch.power.iter_mut().enumerate() {
        let scale = if energy[z] > 0.0 {
            loudness[z].powi(2) / (loudest * energy[z])
        } else {
            0.0
        };
        power.iter_mut().for_each(|p| *p *= scale);
    }

    // Mean over a band and its two neighbours; the outer bands have one and stay (7.1.4).
    let bands = &scratch.power;
    let mut sum = [0.0; RATES];
    for (z, mean) in scratch.averaged.iter_mut().enumerate() {
        *mean = bands[z];
        if z > 0 && z < BANDS - 1 {
            for (k, value) in mean.iter_mut().enumerate() {
                *value = (bands[z - 1][k] + *value + bands[z + 1][k]) / 3.0;
            }
        }
        sum.iter_mut()
            .zip(&*mean)
            .for_each(|(s, value)| *s += value);
    }
    let weights = noise_weights(&sum, &tables.noise_exp);
    if weights.iter().all(|&w| w == 0.0) {
        return Ok(amplitudes);
    }
    for ((amplitude, band), spectrum) in amplitudes
        .iter_mut()
        .zip(&tables.bands)
        .zip(&mut scratch.averaged)
    {
        spectrum
            .iter_mut()
            .zip(&weights)
            .for_each(|(value, w)| *value *= w);
        *amplitude = band_amplitude(spectrum, band);
    }
    Ok(amplitudes)
}

/// Specific basis loudness of a band's RMS in pascals (Formulae 23 to 25).
fn basis_loudness(rms: f64, threshold: f64, stages: &[CompressionStage; 8]) -> f64 {
    let mut loudness = 0.0211964 * rms / 20e-6;
    for stage in stages {
        let ratio = rms / stage.threshold_pa;
        loudness *= (1.0 + ratio * ratio.sqrt()).powf(stage.exp_delta);
    }
    (loudness - threshold).max(0.0)
}

/// Noise suppression weights of the modulation rates from the sum of the averaged spectra over
/// the bands (Formulae 70 and 71).
fn noise_weights(sum: &[f64; RATES], noise_exp: &[f64; RATES]) -> [f64; RATES] {
    const N_RANGE: usize = ENVELOPE / 2 - 2; // 254 (even)
    let mut buf = [0.0_f64; N_RANGE];
    buf.copy_from_slice(&sum[2..ENVELOPE / 2]);
    let mid = N_RANGE / 2;
    let (left, hi_ref, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    let lo = left.iter().copied().max_by(f64::total_cmp).unwrap_or(0.0);
    let median = (lo + *hi_ref) / 2.0;
    let denom = median + 1e-10;
    let raw: [f64; RATES] =
        std::array::from_fn(|k| 0.0856 * sum[k] / denom * noise_exp[k]);
    let floor = 0.05 * raw[2..ENVELOPE / 2].iter().copied().fold(0.0, f64::max);
    raw.map(|w| {
        if w >= floor {
            (w - 0.1407).clamp(0.0, 1.0)
        } else {
            0.0
        }
    })
}

const MAX_MOD_PEAKS: usize = 10;

/// Weighted sum of the modulation peaks of one band (7.1.5).
fn band_amplitude(spectrum: &[f64; RATES], band: &Band) -> f64 {
    // Peak rates with their amplitudes after the weighting of the high rates (Formula 83).
    let (raw_peaks, n_peaks) = modulation_peaks(spectrum);
    if n_peaks == 0 {
        return 0.0;
    }
    let mut peaks = [(0.0_f64, 0.0_f64); MAX_MOD_PEAKS];
    for i in 0..n_peaks {
        let (rate, amplitude) = raw_peaks[i];
        let weight = if rate <= RATE_STEP {
            0.0
        } else if rate <= band.peak_rate {
            band.scale
        } else {
            rate_weight(rate, band.peak_rate, 1.2822, band.q2_high) * band.scale
        };
        peaks[i] = (rate, amplitude * weight);
    }
    let peaks_slice = &peaks[..n_peaks];

    // The fundamental whose harmonics hold the most energy (Formula 91).
    let mut best_found = false;
    let mut best_energy = 0.0_f64;
    let mut best_fundamental = 0.0_f64;
    let mut best_members = [(0.0_f64, 0.0_f64); MAX_MOD_PEAKS];
    let mut best_members_len = 0usize;

    for &(fundamental, _) in peaks_slice.iter().filter(|(rate, _)| *rate > 0.0) {
        let (members, m_len) = harmonics(peaks_slice, fundamental);
        let energy: f64 = members[..m_len].iter().map(|(_, a)| a).sum();
        if !best_found || energy > best_energy {
            best_found = true;
            best_energy = energy;
            best_fundamental = fundamental;
            best_members = members;
            best_members_len = m_len;
        }
    }
    if !best_found {
        return 0.0;
    }
    let members = &best_members[..best_members_len];
    // Formulae 92 to 94; the first of equal amplitudes is the peak.
    let peak = members.iter().fold(
        (0.0, f64::NEG_INFINITY),
        |top, &m| if m.1 > top.1 { m } else { top },
    );
    let gravity = members.iter().map(|(f, a)| f * a).sum::<f64>() / (best_energy + EPSILON);
    let mut amplitude = (1.0 + 0.1 * (gravity - peak.0).abs().powf(0.749)) * best_energy;
    // Formula 95.
    if best_fundamental <= RATE_STEP {
        return 0.0;
    }
    if best_fundamental <= band.peak_rate {
        amplitude *= rate_weight(best_fundamental, band.peak_rate, 0.7066, band.q2_low);
    }
    if amplitude >= 0.074376 {
        amplitude
    } else {
        0.0
    }
}

/// Formula 85.
fn rate_weight(rate: f64, peak_rate: f64, q1: f64, q2: f64) -> f64 {
    let detuning = (rate / peak_rate - peak_rate / rate) * q1;
    (1.0 + detuning * detuning).powf(-q2)
}

/// The peaks near a whole multiple of `fundamental`, the closest one per multiple and no
/// further than 4 % (Formulae 88 to 90).
fn harmonics(peaks: &[Peak], fundamental: f64) -> ([Peak; MAX_MOD_PEAKS], usize) {
    // Multiple, deviation, peak. At most `peaks.len() <= MAX_MOD_PEAKS` distinct multiples.
    let mut closest = [(0.0_f64, 0.0_f64, (0.0_f64, 0.0_f64)); MAX_MOD_PEAKS];
    let mut closest_len = 0usize;
    for &peak in peaks {
        let multiple = (peak.0 / fundamental).round_ties_even();
        if multiple < 1.0 {
            continue;
        }
        let deviation = (peak.0 / (multiple * fundamental) - 1.0).abs();
        match closest[..closest_len].iter_mut().find(|c| c.0 == multiple) {
            Some(c) if deviation < c.1 => *c = (multiple, deviation, peak),
            Some(_) => {}
            None => {
                closest[closest_len] = (multiple, deviation, peak);
                closest_len += 1;
            }
        }
    }
    let mut out = [(0.0_f64, 0.0_f64); MAX_MOD_PEAKS];
    let mut out_len = 0usize;
    for c in &closest[..closest_len] {
        if c.1 < 0.04 {
            out[out_len] = c.2;
            out_len += 1;
        }
    }
    (out, out_len)
}

/// Rate in Hz and amplitude of up to ten most prominent peaks, by rising rate (7.1.5.1).
fn modulation_peaks(spectrum: &[f64; RATES]) -> ([Peak; MAX_MOD_PEAKS], usize) {
    let range = &spectrum[2..ENVELOPE / 2];
    // At most (254 - 2) / 2 + 1 = 127 local maxima exist in `range`.
    let mut peaks = [(0usize, 0.0_f64); 128];
    let mut len = 0usize;
    let mut i = 1;
    while i + 1 < range.len() {
        // A flat top counts as one peak, at its middle.
        let mut end = i + 1;
        while end + 1 < range.len() && range[end] == range[i] {
            end += 1;
        }
        if range[i - 1] < range[i] && range[end] < range[i] {
            let height = range[i];
            let mut left = height;
            for &v in range[..i].iter().rev() {
                if v > height {
                    break;
                }
                if v < left {
                    left = v;
                }
            }
            let mut right = height;
            for &v in &range[end..] {
                if v > height {
                    break;
                }
                if v < right {
                    right = v;
                }
            }
            peaks[len] = ((i + end - 1) / 2 + 2, height - left.max(right));
            len += 1;
        }
        i = end;
    }
    if len > MAX_MOD_PEAKS {
        // Tie-break by ascending bin index `p.0` to match the stable sort order of the
        // original ascending-index scan without heap allocation.
        let by_prominence =
            |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        peaks[..len].select_nth_unstable_by(MAX_MOD_PEAKS - 1, by_prominence);
        len = MAX_MOD_PEAKS;
        peaks[..len].sort_unstable_by_key(|p| p.0);
    }
    let highest = peaks[..len]
        .iter()
        .map(|p| spectrum[p.0])
        .fold(0.0, f64::max);
    let mut out = [(0.0_f64, 0.0_f64); MAX_MOD_PEAKS];
    let mut out_len = 0usize;
    for &(k, _) in &peaks[..len] {
        if spectrum[k] <= 0.05 * highest {
            continue;
        }
        let [before, at, after] = [spectrum[k - 1], spectrum[k], spectrum[k + 1]];
        // The vertex of the parabola through the three bins (Formulae 73 to 76).
        let curvature = (before - 2.0 * at + after) / 2.0;
        let offset = if curvature.abs() > EPSILON {
            (before - after) / (4.0 * curvature)
        } else {
            0.0
        };
        let rate = (k as f64 + offset) * RATE_STEP;
        out[out_len] = (rate + rate_bias(rate), before + at + after);
        out_len += 1;
    }
    (out, out_len)
}

/// Bias correction of a fitted modulation rate (Formulae 78 to 81).
fn rate_bias(rate: f64) -> f64 {
    let bin = (rate / RATE_STEP).floor();
    let error = |theta: usize| (bin + theta as f64 / 32.0) * RATE_STEP - (rate + RATE_BIAS[theta]);
    let (mut closest, mut least) = (0, error(0).abs());
    for theta in 1..=32 {
        let distance = error(theta).abs();
        if distance < least {
            (closest, least) = (theta, distance);
        }
    }
    let upper = if closest > 0 && error(closest) * error(closest - 1) < 0.0 {
        closest
    } else {
        closest + 1
    };
    let (e0, e1) = (error(upper - 1), error(upper));
    let step = if (e1 - e0).abs() > EPSILON {
        e1 - e0
    } else {
        EPSILON
    };
    RATE_BIAS[upper - 1] - (RATE_BIAS[upper] - RATE_BIAS[upper - 1]) * e0 / step
}

/// Roughness R(l50) in asper at 50 Hz from the block amplitudes (7.1.7 and 7.1.9).
fn time_dependent_roughness(times: &[f64], amplitudes: &[Bands]) -> Vec<f64> {
    let slopes = hermite_slopes(times, amplitudes);
    let last = times[times.len() - 1];
    let count = (last * OUTPUT_RATE).floor() as usize + 1;
    let (rise, fall) = (
        (-1.0 / (OUTPUT_RATE * 0.0625)).exp(),
        (-1.0 / (OUTPUT_RATE * 0.5)).exp(),
    );
    let mut smoothed = [0.0; BANDS];
    let mut block = 0;
    (0..count)
        .map(|l50| {
            let time = l50 as f64 / OUTPUT_RATE;
            while block + 2 < times.len() && time >= times[block + 1] {
                block += 1;
            }
            let step = times[block + 1] - times[block];
            let s = (time - times[block]) / step;
            let (from, to) = (&amplitudes[block], &amplitudes[block + 1]);
            let (slope_from, slope_to) = (&slopes[block], &slopes[block + 1]);
            let estimate: Bands = std::array::from_fn(|z| {
                let value = (1.0 + 2.0 * s) * (1.0 - s).powi(2) * from[z]
                    + s * (1.0 - s).powi(2) * step * slope_from[z]
                    + s * s * (3.0 - 2.0 * s) * to[z]
                    + s * s * (s - 1.0) * step * slope_to[z];
                value.max(0.0)
            });
            // Formulae 104 to 108.
            let mean = estimate.iter().sum::<f64>() / BANDS as f64;
            let rms = (estimate.iter().map(|v| v * v).sum::<f64>() / BANDS as f64).sqrt();
            let spread = if mean > EPSILON { rms / mean } else { 0.0 };
            let exponent = 0.37106 * ((1.6407 * (spread - 2.5804)).tanh() + 1.0) * 0.5 + 0.58449;
            for (value, estimate) in smoothed.iter_mut().zip(estimate) {
                let target = C_R * estimate.powf(exponent);
                // Formulae 109 and 110.
                let keep = match l50 {
                    0 => 0.0,
                    _ if target >= *value => rise,
                    _ => fall,
                };
                *value = target * (1.0 - keep) + *value * keep;
            }
            BAND_STEP * smoothed.iter().sum::<f64>()
        })
        .collect()
}

/// Slopes of the piecewise cubic Hermite interpolation that keeps the data's monotonicity
/// (Fritsch and Butland), with the three-point rule at the ends, as MATLAB's and SciPy's
/// `pchip`. Takes two points or more.
fn hermite_slopes(times: &[f64], values: &[Bands]) -> Vec<Bands> {
    let steps: Vec<f64> = times.windows(2).map(|t| t[1] - t[0]).collect();
    let secant = |i: usize, z: usize| (values[i + 1][z] - values[i][z]) / steps[i];
    let end_slope = |h0: f64, h1: f64, m0: f64, m1: f64| {
        let slope = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if slope * m0 <= 0.0 {
            0.0
        } else if m0 * m1 <= 0.0 && slope.abs() > 3.0 * m0.abs() {
            3.0 * m0
        } else {
            slope
        }
    };
    let last = steps.len();
    (0..=last)
        .map(|i| {
            std::array::from_fn(|z| {
                if last == 1 {
                    secant(0, z)
                } else if i == 0 {
                    end_slope(steps[0], steps[1], secant(0, z), secant(1, z))
                } else if i == last {
                    let (near, far) = (last - 1, last - 2);
                    end_slope(steps[near], steps[far], secant(near, z), secant(far, z))
                } else {
                    let (m0, m1) = (secant(i - 1, z), secant(i, z));
                    if m0 * m1 <= 0.0 {
                        return 0.0;
                    }
                    let w0 = 2.0 * steps[i] + steps[i - 1];
                    let w1 = steps[i] + 2.0 * steps[i - 1];
                    (w0 + w1) / (w0 / m0 + w1 / m1)
                }
            })
        })
        .collect()
}

/// The 90th percentile of R(l50) after the settling time (7.1.10).
fn single_value(mut roughness: Vec<f64>) -> f64 {
    let slice = if roughness.len() > SETTLING {
        &mut roughness[SETTLING..]
    } else {
        &mut roughness[..]
    };
    let position = 0.9 * (slice.len() - 1) as f64;
    let lo = position.floor() as usize;
    let hi = position.ceil() as usize;
    let (_, lower_ref, right) = slice.select_nth_unstable_by(lo, f64::total_cmp);
    let lower = *lower_ref;
    let upper = if hi == lo {
        lower
    } else {
        right
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .unwrap_or(lower)
    };
    lower + (upper - lower) * position.fract()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Clause 7: a 1 kHz tone fully modulated at 70 Hz, 60 dB overall, is 1 asper.
    #[test]
    fn reference_tone_is_one_asper() {
        let rms = 20e-6 * 10f64.powf(60.0 / 20.0);
        // The modulated tone's mean square is (1 + 1/2) / 2.
        let amplitude = rms / 0.75_f64.sqrt();
        let tone: Vec<Float> = (0..4 * 48_000)
            .map(|n| {
                let phase = 2.0 * PI * f64::from(n) / RATE;
                let envelope = 1.0 + (70.0 * phase).sin();
                (amplitude * envelope * (1000.0 * phase).sin()) as Float
            })
            .collect();
        let roughness = roughness_ecma(&tone).unwrap();
        assert!((roughness - 1.0).abs() <= 0.02, "{roughness} asper");
    }
}
