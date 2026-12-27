//! Spectral contrast of the fused pass: the band edges, the contrast of one frame, and its
//! mean and std over the sounding frames (the `contrast` feature).
//! `feature/spectral.rs` holds the standalone `spectral_contrast`; the analysis does not call it.

use ndarray::Array2;

use crate::feature::frame_stats::series_std;
use crate::types::Float;

/// Number of spectral contrast bands.
pub(crate) const N_CONTRAST_BANDS: usize = 6;

/// The contrast bands as `(start, end)` FFT bin ranges: `N_CONTRAST_BANDS` log-spaced bands
/// from 200 Hz to half the sample rate. `freqs` holds the bin center frequencies.
pub(crate) fn contrast_band_bins(
    freqs: &[Float],
    sr_f: Float,
    n_bins: usize,
) -> Vec<(usize, usize)> {
    let fmin: Float = 200.0;
    let fmax = sr_f / 2.0;
    let mut band_edges = vec![fmin];
    for i in 1..=N_CONTRAST_BANDS {
        band_edges.push(fmin * (fmax / fmin).powf(i as Float / N_CONTRAST_BANDS as Float));
    }
    (0..N_CONTRAST_BANDS)
        .map(|b| {
            let lo = band_edges[b];
            let hi = band_edges[b + 1];
            let start = freqs.iter().position(|&freq| freq >= lo).unwrap_or(0);
            let end = freqs
                .iter()
                .position(|&freq| freq >= hi)
                .unwrap_or(n_bins);
            (start, end)
        })
        .collect()
}

/// Spectral contrast of one frame: per band the log ratio of the peak to the valley magnitude,
/// then the log of the mean magnitude. `contrast_bands` comes from [`contrast_band_bins`].
pub(crate) fn frame_contrast(
    contrast_bands: &[(usize, usize)],
    mag_col: &[Float],
    cent_den: Float,
    n_bins: usize,
    band_vals: &mut Vec<Float>,
) -> [Float; N_CONTRAST_BANDS + 1] {
    let contrast_quantile: Float = 0.02;
    let mut contrast_bands_out = [0.0_f32; N_CONTRAST_BANDS + 1];
    for (b, &(sb, eb)) in contrast_bands.iter().enumerate() {
        if sb >= eb {
            continue;
        }
        let bn = eb - sb;
        // Reuse scratch buffer for this band's magnitudes.
        band_vals.clear();
        band_vals.extend(mag_col[sb..eb].iter().map(|&m| m.max(1e-10)));
        // Partial sort: O(n) instead of O(n log n)
        let q_idx = ((bn as Float * contrast_quantile) as usize).min(bn - 1);
        band_vals.select_nth_unstable_by(q_idx, Float::total_cmp);
        let valley = band_vals[q_idx];
        let peak_idx = (bn - 1).saturating_sub(q_idx);
        band_vals.select_nth_unstable_by(peak_idx, Float::total_cmp);
        let peak = band_vals[peak_idx];
        contrast_bands_out[b] = peak.log10() - valley.log10();
    }
    let mean_mag = cent_den / n_bins as Float; // cent_den = sum of mag
    contrast_bands_out[N_CONTRAST_BANDS] = mean_mag.max(1e-10).log10();
    contrast_bands_out
}

/// Mean of each row of the per-frame contrast (`N_CONTRAST_BANDS + 1` x n_frames) over the
/// sounding frames; 0 when no frame sounds.
pub(crate) fn contrast_mean(contrast_frames: &Array2<Float>, sounding: &[usize]) -> Vec<Float> {
    contrast_frames
        .rows()
        .into_iter()
        .map(|row| {
            sounding.iter().fold(0.0_f32, |sum, &t| sum + row[t])
                / sounding.len().max(1) as Float
        })
        .collect::<Vec<Float>>()
}

/// Population std of each row of the per-frame contrast over the sounding frames.
pub(crate) fn contrast_std(contrast_frames: &Array2<Float>, sounding: &[usize]) -> Vec<Float> {
    contrast_frames
        .rows()
        .into_iter()
        .map(|row| series_std(&sounding.iter().map(|&t| row[t]).collect::<Vec<Float>>()))
        .collect::<Vec<Float>>()
}
