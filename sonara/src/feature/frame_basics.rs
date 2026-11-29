//! The base measurements of one frame as the fused pass takes them: the power and magnitude
//! spectrum with the centroid, the RMS, and bandwidth, rolloff and flatness (the `centroid`,
//! `rms`, `bandwidth`, `rolloff` and `flatness` features). `feature/spectral.rs` holds the
//! standalone functions of the same names; the analysis does not call those.

use crate::types::Float;

/// Power and magnitude of every bin, computed once per frame, with the sum of the magnitudes
/// and the spectral centroid.
pub(crate) fn frame_power_mag_centroid(
    fft_out: &[num_complex::Complex<Float>],
    freqs_raw: &[Float],
    n_bins: usize,
) -> (Vec<Float>, Vec<Float>, Float, Float) {
    let mut power_col = vec![0.0_f32; n_bins];
    let mut mag_col = vec![0.0_f32; n_bins];
    let mut cent_num = 0.0_f32;
    let mut cent_den = 0.0_f32;

    for i in 0..n_bins {
        let pwr = fft_out[i].norm_sqr();
        let mag = pwr.sqrt();
        power_col[i] = pwr;
        mag_col[i] = mag;
        cent_num += freqs_raw[i] * mag;
        cent_den += mag;
    }

    let centroid = if cent_den > 0.0 {
        cent_num / cent_den
    } else {
        0.0
    };
    (power_col, mag_col, cent_den, centroid)
}

/// RMS of the frame's samples, from the time domain.
pub(crate) fn frame_rms(y_raw: &[Float], start: usize, n_fft: usize) -> Float {
    let mut sum_sq = 0.0_f32;
    for i in 0..n_fft {
        sum_sq += y_raw[start + i] * y_raw[start + i];
    }
    (sum_sq / n_fft as Float).sqrt()
}

/// Bandwidth, rolloff and flatness of one frame, and the three aggression measures that
/// are summed in the same loop over the bins.
#[allow(clippy::too_many_arguments)]
pub(crate) fn frame_bandwidth_rolloff_flatness(
    extended: bool,
    wants_aggression: bool,
    n_bins: usize,
    freqs_raw: &[Float],
    mag_col: &[Float],
    power_col: &[Float],
    centroid: Float,
    cent_den: Float,
) -> (Float, Float, Float, Float, Float, Float) {
    let roll_percent: Float = 0.85;
    let mut aggression_high_energy_ratio = 0.0;
    let mut aggression_high_flatness = 0.0;
    let mut aggression_peak_ratio = 0.0;

    let (bandwidth, rolloff, flatness) = if extended {
        // Bandwidth — reuse mag_col
        let bw = if cent_den > 0.0 {
            let mut bw_num = 0.0_f32;
            for i in 0..n_bins {
                let dev = freqs_raw[i] - centroid;
                bw_num += mag_col[i] * dev * dev;
            }
            (bw_num / cent_den).sqrt()
        } else {
            0.0
        };

        // Rolloff — reuse mag_col
        let threshold = roll_percent * cent_den; // cent_den == sum of mag
        let mut cumsum = 0.0_f32;
        let mut ro = 0.0_f32;
        for i in 0..n_bins {
            cumsum += mag_col[i];
            if cumsum >= threshold {
                ro = freqs_raw[i];
                break;
            }
        }

        // Flatness — on power_col directly
        let amin: Float = 1e-10;
        let mut log_sum = 0.0_f32;
        let mut arith_sum = 0.0_f32;
        let mut aggression_total = 0.0_f32;
        let mut aggression_high_total = 0.0_f32;
        let mut aggression_high_log_sum = 0.0_f32;
        let mut aggression_high_arith_sum = 0.0_f32;
        let mut aggression_high_count = 0_usize;
        let mut aggression_strongest = [0.0_f32; 8];
        if wants_aggression {
            for i in 0..n_bins {
                let v = power_col[i].max(amin);
                let log_v = v.ln();
                log_sum += log_v;
                arith_sum += v;
                let power = power_col[i];
                aggression_total += power;
                if freqs_raw[i] >= 4_000.0 {
                    aggression_high_total += power;
                    aggression_high_log_sum += log_v;
                    aggression_high_arith_sum += v;
                    aggression_high_count += 1;
                }
                if power > aggression_strongest[0] {
                    aggression_strongest[0] = power;
                    aggression_strongest.sort_by(Float::total_cmp);
                }
            }
        }
        if !wants_aggression {
            for &power in power_col.iter().take(n_bins) {
                let v = power.max(amin);
                log_sum += v.ln();
                arith_sum += v;
            }
        }
        let geo_mean = (log_sum / n_bins as Float).exp();
        let arith_mean = arith_sum / n_bins as Float;
        let fl = if arith_mean > 0.0 {
            geo_mean / arith_mean
        } else {
            0.0
        };
        if wants_aggression {
            const EPS: Float = 1.0e-12;
            let high_mean = aggression_high_arith_sum / aggression_high_count.max(1) as Float;
            aggression_high_energy_ratio = aggression_high_total / (aggression_total + EPS);
            aggression_high_flatness = if high_mean > 0.0 {
                (aggression_high_log_sum / aggression_high_count.max(1) as Float).exp()
                    / high_mean
            } else {
                0.0
            };
            aggression_peak_ratio =
                aggression_strongest.iter().sum::<Float>() / (aggression_total + EPS);
        }

        (bw, ro, fl)
    } else {
        (0.0, 0.0, 0.0)
    };
    (
        bandwidth,
        rolloff,
        flatness,
        aggression_high_energy_ratio,
        aggression_high_flatness,
        aggression_peak_ratio,
    )
}
