//! The frame pass of the analysis: one FFT per frame computes the per-frame values of every
//! requested feature, in parallel and in bounded chunks, and the results are accumulated in
//! frame order. The formulas themselves live in the feature files this pass calls.

use ndarray::{Array1, Array2};
use rayon::prelude::*;

use super::config::AnalysisConfig;
use super::pipeline::{HOP_LENGTH, N_BINS, N_FFT, N_MELS, PARALLEL_THRESHOLD};
use super::tables::AnalysisTables;
use crate::core::fft;
use crate::feature::aggression::aggression_frame_crest_db;
use crate::feature::contrast::{frame_contrast, N_CONTRAST_BANDS};
use crate::feature::frame_basics::{
    frame_bandwidth_rolloff_flatness, frame_power_mag_centroid, frame_rms,
};
use crate::feature::hpss::{hpss_kernel, hpss_median, HpssStream};
use crate::feature::spectral_shape::{
    spectral_shape_decrease, spectral_shape_moments, spectral_shape_octave_bands,
    spectral_shape_slope,
};
use crate::feature::spectral_texture::{
    spectral_texture_flux, spectral_texture_frame, spectral_texture_irregularity,
};
use crate::feature::tuning::tuning_frame;
use crate::types::Float;

/// Per-frame results from the fused FFT pass.
struct FrameResult {
    mel_col: Vec<Float>,
    centroid: Float,
    rms: Float,
    bandwidth: Float,
    rolloff: Float,
    flatness: Float,
    chroma_col: [Float; 12],
    // Fused tonal + contrast (only populated when extended)
    contrast_bands: [Float; N_CONTRAST_BANDS + 1],
    hpcp_col: [Float; 12],
    dissonance: Float,
    /// Skewness, excess kurtosis, slope, decrease; `None` where undefined.
    spectral_shape: [Option<f64>; 4],
    /// Crest, entropy, irregularity; `None` where undefined.
    spectral_texture: [Option<f64>; 3],
    /// Normalized spectrum for the flux; `None` when silent or unwanted.
    texture_norm: Option<Vec<Float>>,
    /// Tuning vote `[re, im, wsum]`; zeros when unwanted.
    tuning: [f64; 3],
    /// `(|X|, its median over frequency)` for `hpss`; `None` when unwanted.
    hpss: Option<(Vec<Float>, Vec<Float>)>,
    aggression_crest_db: Float,
    aggression_high_energy_ratio: Float,
    aggression_high_flatness: Float,
    aggression_peak_ratio: Float,
}

/// What the frame pass hands to the track-level part of the analysis: the per-frame series,
/// the accumulators and the flags it resolved.
pub(crate) struct FramePass {
    pub(crate) n_frames: usize,
    pub(crate) mel_spec: Array2<Float>,
    pub(crate) centroids: Array1<Float>,
    pub(crate) rms_frames: Array1<Float>,
    pub(crate) bandwidths: Array1<Float>,
    pub(crate) rolloffs: Array1<Float>,
    pub(crate) flatnesses: Array1<Float>,
    pub(crate) chroma_raw: Array2<Float>,
    pub(crate) contrast_frames: Array2<Float>,
    pub(crate) hpcp_raw: Array2<Float>,
    pub(crate) aggression_crest_db: Option<Vec<Float>>,
    pub(crate) aggression_dissonance: Option<Vec<Float>>,
    pub(crate) aggression_high_energy_ratio: Option<Vec<Float>>,
    pub(crate) aggression_high_flatness: Option<Vec<Float>>,
    pub(crate) aggression_peak_ratio: Option<Vec<Float>>,
    pub(crate) wants_spectral_shape: bool,
    pub(crate) wants_spectral_texture: bool,
    pub(crate) wants_tuning: bool,
    pub(crate) shape_sum: [f64; 4],
    pub(crate) shape_count: [usize; 4],
    pub(crate) texture_sum: [f64; 4],
    pub(crate) texture_count: [usize; 4],
    pub(crate) flux_sq_sum: f64,
    pub(crate) tuning_sum: [f64; 3],
    pub(crate) tuning_frames: usize,
    pub(crate) dissonance_acc: Float,
    pub(crate) hpss_percussive_ratio: Option<Float>,
}

/// The frame pass: one FFT per frame, the per-frame values of every requested feature, and
/// their accumulation in frame order. `y_padded` is the signal with `N_FFT / 2` zeros on each
/// side and holds at least `N_FFT` samples.
pub(crate) fn frame_pass(
    y_padded: &[Float],
    sr: u32,
    tables: &AnalysisTables,
    config: &AnalysisConfig,
    extended: bool,
    frame_chunk: usize,
) -> FramePass {
    let n = y_padded.len();
    let n_fft = N_FFT;
    let hop_length = HOP_LENGTH;
    let n_mels = N_MELS;
    let n_bins = N_BINS;
    let wants_aggression = config.needs_aggression();
    let win_raw = tables.win_padded.as_slice().unwrap();

    let n_frames = 1 + (n - n_fft) / hop_length;
    let mut mel_spec = Array2::<Float>::zeros((n_mels, n_frames));
    let mut centroids = Array1::<Float>::zeros(n_frames);
    let mut rms_frames = Array1::<Float>::zeros(n_frames);
    let mut bandwidths = if extended {
        Array1::<Float>::zeros(n_frames)
    } else {
        Array1::zeros(0)
    };
    let mut rolloffs = if extended {
        Array1::<Float>::zeros(n_frames)
    } else {
        Array1::zeros(0)
    };
    let mut flatnesses = if extended {
        Array1::<Float>::zeros(n_frames)
    } else {
        Array1::zeros(0)
    };
    let mut chroma_raw = if extended {
        Array2::<Float>::zeros((12, n_frames))
    } else {
        Array2::zeros((0, 0))
    };
    // Per-frame contrast, for `spectral_contrast_mean` and `spectral_contrast_std`.
    let mut contrast_frames = if extended {
        Array2::<Float>::zeros((N_CONTRAST_BANDS + 1, n_frames))
    } else {
        Array2::zeros((0, 0))
    };
    // Fused HPCP (accumulated per-frame, normalized+averaged post-loop)
    let mut hpcp_raw = if extended {
        Array2::<Float>::zeros((12, n_frames))
    } else {
        Array2::zeros((0, 0))
    };
    // Fused contrast + dissonance accumulators
    let mut aggression_crest_db = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_dissonance = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_high_energy_ratio = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_high_flatness = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_peak_ratio = wants_aggression.then(|| vec![0.0; n_frames]);

    let wants_spectral_shape = extended && config.wants("spectral_shape");
    let shape_bands = if wants_spectral_shape {
        spectral_shape_octave_bands(sr, n_fft, n_bins)
    } else {
        Vec::new()
    };
    let mut shape_sum = [0.0_f64; 4];
    let mut shape_count = [0_usize; 4];

    let wants_spectral_texture = extended && config.wants("spectral_texture");
    // Flux, crest, entropy, irregularity: sum and count of defined frames.
    let mut texture_sum = [0.0_f64; 4];
    let mut texture_count = [0_usize; 4];
    let mut flux_sq_sum = 0.0_f64;
    // Previous frame's normalized spectrum, carried across chunks.
    let mut texture_prev: Option<Vec<Float>> = None;

    // Not gated on `extended`: it only reads the magnitude column.
    let wants_tuning = config.wants("tuning");
    // Σ re, Σ im, Σ weight of the frame votes, and how many frames voted.
    let mut tuning_sum = [0.0_f64; 3];
    let mut tuning_frames = 0_usize;

    // Opt-in and not gated on `extended`: it reads the magnitude column.
    let wants_hpss = config.wants("hpss");
    let (hpss_frames, hpss_bins) = hpss_kernel(sr, n_fft, hop_length);
    let mut hpss_stream = wants_hpss.then(|| HpssStream::new(n_bins, n_frames, hpss_frames));

    let freqs_raw = tables.freqs.as_slice().unwrap();

    let compute_frame = |t: usize| -> FrameResult {
        let start = t * hop_length;
        let mut fft_in = vec![0.0_f32; n_fft];
        for i in 0..n_fft {
            fft_in[i] = y_padded[start + i] * win_raw[i];
        }
        let mut fft_out = vec![num_complex::Complex::new(0.0, 0.0); n_bins];
        fft::rfft(&mut fft_in, &mut fft_out).expect("FFT failed");

        let (power_col, mag_col, cent_den, centroid) =
            frame_power_mag_centroid(&fft_out, freqs_raw, n_bins);

        let rms = frame_rms(y_padded, start, n_fft);

        let aggression_crest_db =
            aggression_frame_crest_db(wants_aggression, y_padded, start, n_fft, rms);
        let (
            bandwidth,
            rolloff,
            flatness,
            aggression_high_energy_ratio,
            aggression_high_flatness,
            aggression_peak_ratio,
        ) = frame_bandwidth_rolloff_flatness(
            extended,
            wants_aggression,
            n_bins,
            freqs_raw,
            &mag_col,
            &power_col,
            centroid,
            cent_den,
        );

        let spectral_shape = if wants_spectral_shape {
            let (skewness, kurtosis) =
                spectral_shape_moments(&mag_col, freqs_raw, centroid, cent_den, bandwidth).unzip();
            [
                skewness,
                kurtosis,
                spectral_shape_slope(&power_col, &shape_bands),
                spectral_shape_decrease(&mag_col),
            ]
        } else {
            [None; 4]
        };

        let mut spectral_texture = [None; 3];
        let texture_norm = if wants_spectral_texture {
            spectral_texture_frame(&mag_col, cent_den).map(|f| {
                spectral_texture[0] = Some(f.crest);
                spectral_texture[1] = Some(f.entropy);
                f.p
            })
        } else {
            None
        };

        let tuning = if wants_tuning {
            tuning_frame(&mag_col, sr, n_fft)
        } else {
            [0.0; 3]
        };

        // Sparse mel projection
        let mel_col: Vec<Float> = tables
            .sparse_mel
            .iter()
            .map(|(start_bin, weights)| {
                let mut sum = 0.0;
                for (k, &w) in weights.iter().enumerate() {
                    sum += w * power_col[start_bin + k];
                }
                sum
            })
            .collect();

        // Sparse chroma projection
        let mut chroma_col = [0.0_f32; 12];
        if extended {
            for (c, (sb, weights)) in tables.sparse_chroma.iter().enumerate() {
                let mut sum = 0.0;
                for (k, &w) in weights.iter().enumerate() {
                    sum += w * power_col[sb + k];
                }
                chroma_col[c] = sum;
            }
        }

        let contrast_bands_out =
            frame_contrast(extended, &tables.contrast_bands, &mag_col, cent_den, n_bins);

        // --- Fused HPCP + dissonance (inline, sharing peak detection) ---
        let mut hpcp_col = [0.0_f32; 12];
        let mut frame_diss = 0.0_f32;
        if extended {
            let (peaks_freq, peaks_mag, n_peaks) =
                crate::tonal::fused_spectral_peaks(&mag_col, freqs_raw, n_bins);

            if wants_spectral_texture {
                spectral_texture[2] = spectral_texture_irregularity(&peaks_freq, &peaks_mag);
            }

            crate::tonal::fused_hpcp_add(
                &mut hpcp_col,
                n_peaks,
                &peaks_freq,
                &peaks_mag,
                tables.harmonic_weights,
            );

            frame_diss = crate::tonal::fused_frame_dissonance(n_peaks, &peaks_freq, &peaks_mag);
        }

        FrameResult {
            mel_col,
            centroid,
            rms,
            bandwidth,
            rolloff,
            flatness,
            chroma_col,
            contrast_bands: contrast_bands_out,
            hpcp_col,
            dissonance: frame_diss,
            spectral_shape,
            spectral_texture,
            texture_norm,
            tuning,
            // The median over frequency needs only this frame, so it runs here.
            hpss: wants_hpss.then(|| {
                let percussive = hpss_median(&mag_col, hpss_bins);
                (mag_col, percussive)
            }),
            aggression_crest_db,
            aggression_high_energy_ratio,
            aggression_high_flatness,
            aggression_peak_ratio,
        }
    };

    // Scatter frame results into arrays, in frame order. Accumulators run
    // across chunks so every sum adds in the same order as one pass.
    let mut dissonance_acc = 0.0_f32;
    let mut scatter_results = |base: usize,
                               frame_results: Vec<FrameResult>,
                               fluxes: Vec<Option<f64>>| {
        let d_acc = &mut dissonance_acc;

        for (i, fr) in frame_results.into_iter().enumerate() {
            let t = base + i;
            centroids[t] = fr.centroid;
            rms_frames[t] = fr.rms;
            if extended {
                bandwidths[t] = fr.bandwidth;
                rolloffs[t] = fr.rolloff;
                flatnesses[t] = fr.flatness;
                for c in 0..12 {
                    chroma_raw[(c, t)] = fr.chroma_col[c];
                }
                for b in 0..N_CONTRAST_BANDS + 1 {
                    contrast_frames[(b, t)] = fr.contrast_bands[b];
                }
                for c in 0..12 {
                    hpcp_raw[(c, t)] = fr.hpcp_col[c];
                }
                *d_acc += fr.dissonance;
            }
            for (i, v) in fr.spectral_shape.into_iter().enumerate() {
                if let Some(v) = v {
                    shape_sum[i] += v;
                    shape_count[i] += 1;
                }
            }
            if wants_spectral_texture {
                if let Some(flux) = fluxes[i] {
                    texture_sum[0] += flux;
                    flux_sq_sum += flux * flux;
                    texture_count[0] += 1;
                }
                for (i, v) in fr.spectral_texture.into_iter().enumerate() {
                    if let Some(v) = v {
                        texture_sum[i + 1] += v;
                        texture_count[i + 1] += 1;
                    }
                }
            }
            tuning_frames += (fr.tuning[2] > 0.0) as usize;
            for (sum, v) in tuning_sum.iter_mut().zip(fr.tuning) {
                *sum += v;
            }
            if wants_aggression {
                aggression_crest_db.as_mut().unwrap()[t] = fr.aggression_crest_db;
                aggression_dissonance.as_mut().unwrap()[t] = fr.dissonance;
                aggression_high_energy_ratio.as_mut().unwrap()[t] = fr.aggression_high_energy_ratio;
                aggression_high_flatness.as_mut().unwrap()[t] = fr.aggression_high_flatness;
                aggression_peak_ratio.as_mut().unwrap()[t] = fr.aggression_peak_ratio;
            }
            for (m, val) in fr.mel_col.into_iter().enumerate() {
                mel_spec[(m, t)] = val;
            }
        }
    };

    // Bounded chunks keep at most `frame_chunk` frame results (and their
    // normalized spectra) alive at once.
    let frame_chunk = frame_chunk.max(1);
    let mut base = 0;
    while base < n_frames {
        let end = base.saturating_add(frame_chunk).min(n_frames);
        let mut frame_results: Vec<FrameResult> = if n_frames >= PARALLEL_THRESHOLD {
            (base..end)
                .into_par_iter()
                .map(&compute_frame)
                .collect()
        } else {
            (base..end).map(&compute_frame).collect()
        };
        // The median over time looks ahead: the stream holds each frame back
        // until its window is complete, across chunks and at the track's end.
        if let Some(stream) = hpss_stream.as_mut() {
            let columns = frame_results.iter_mut().filter_map(|f| f.hpss.take());
            stream.push(columns, n_frames >= PARALLEL_THRESHOLD);
        }
        // Flux pairs each frame with its predecessor (the previous chunk's last
        // frame for the first one); computed in parallel, summed in frame order.
        let fluxes: Vec<Option<f64>> = if wants_spectral_texture {
            let flux_at = |i: usize| {
                let prev = match i {
                    0 => texture_prev.as_deref(),
                    _ => frame_results[i - 1].texture_norm.as_deref(),
                };
                Some(spectral_texture_flux(
                    prev?,
                    frame_results[i].texture_norm.as_deref()?,
                ))
            };
            let fluxes = if n_frames >= PARALLEL_THRESHOLD {
                (0..frame_results.len())
                    .into_par_iter()
                    .map(flux_at)
                    .collect()
            } else {
                (0..frame_results.len()).map(flux_at).collect()
            };
            texture_prev = frame_results.last().and_then(|f| f.texture_norm.clone());
            fluxes
        } else {
            Vec::new()
        };
        scatter_results(base, frame_results, fluxes);
        base = end;
    }
    let hpss_percussive_ratio = hpss_stream.map(|stream| stream.ratio());

    FramePass {
        n_frames,
        mel_spec,
        centroids,
        rms_frames,
        bandwidths,
        rolloffs,
        flatnesses,
        chroma_raw,
        contrast_frames,
        hpcp_raw,
        aggression_crest_db,
        aggression_dissonance,
        aggression_high_energy_ratio,
        aggression_high_flatness,
        aggression_peak_ratio,
        wants_spectral_shape,
        wants_spectral_texture,
        wants_tuning,
        shape_sum,
        shape_count,
        texture_sum,
        texture_count,
        flux_sq_sum,
        tuning_sum,
        tuning_frames,
        dissonance_acc,
        hpss_percussive_ratio,
    }
}
