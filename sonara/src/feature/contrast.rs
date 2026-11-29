//! Spectral contrast of one frame as the fused pass takes it (the `contrast` feature).
//! `feature/spectral.rs` holds the standalone `spectral_contrast`; the analysis does not call it.

use crate::types::Float;

/// Number of spectral contrast bands.
pub(crate) const N_CONTRAST_BANDS: usize = 6;

/// Spectral contrast of one frame: per band the log ratio of the peak to the valley magnitude,
/// then the log of the mean magnitude. The band edges come from `analyze/tables.rs`; the mean
/// and the std over the sounding frames are taken in `analyze/pipeline.rs`.
pub(crate) fn frame_contrast(
    extended: bool,
    contrast_bands: &[(usize, usize)],
    mag_col: &[Float],
    cent_den: Float,
    n_bins: usize,
) -> [Float; N_CONTRAST_BANDS + 1] {
    let contrast_quantile: Float = 0.02;
    let mut contrast_bands_out = [0.0_f32; N_CONTRAST_BANDS + 1];
    if extended {
        for (b, &(sb, eb)) in contrast_bands.iter().enumerate() {
            if sb >= eb {
                continue;
            }
            let bn = eb - sb;
            // Collect magnitudes for this band into a small buffer
            let mut band_vals: Vec<Float> = (sb..eb).map(|f| mag_col[f].max(1e-10)).collect();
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
    }
    contrast_bands_out
}
