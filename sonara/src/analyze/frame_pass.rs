//! The frame pass of the analysis: one FFT per frame computes the per-frame values of every
//! requested feature, in parallel and in bounded chunks, and the results are accumulated in
//! frame order. The formulas themselves live in the feature files this pass calls.

use ndarray::{Array1, Array2};
use rayon::prelude::*;

use super::config::AnalysisConfig;
use super::pipeline::{HOP_LENGTH, N_BINS, N_FFT, N_MELS, PARALLEL_THRESHOLD};
use super::tables::AnalysisTables;
use crate::core::fft;
use crate::feature::bar_levels::{band_bins, frame_band_power};
use crate::feature::chroma::frame_chroma;
use crate::feature::contrast::{frame_contrast, N_CONTRAST_BANDS};
use crate::feature::frame_basics::{
    frame_bandwidth_rolloff_flatness, frame_power_mag_centroid, frame_rms, FrameSpectralBasics,
};
use crate::feature::hpss::{hpss_kernel, hpss_median, HpssStream};
use crate::feature::repet::RepetStream;
use crate::feature::spectral_shape::{
    spectral_shape_decrease, spectral_shape_moments, spectral_shape_octave_bands,
    spectral_shape_slope_with_scratch,
};
use crate::feature::spectral_texture::{
    spectral_texture_flux, spectral_texture_frame, spectral_texture_irregularity_with_scratch,
};
use crate::feature::tuning::{tuning_bin_range, tuning_frame};
use crate::tonal::FusedPeakScratch;
use crate::types::Float;

/// Per-frame results from the fused FFT pass.
struct FrameResult {
    mel_col: [Float; N_MELS],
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
    /// `(|X|, its median over frequency)` for `hpss`, `bar_levels` and `structure`; `None`
    /// when unwanted.
    hpss: Option<(Vec<Float>, Vec<Float>)>,
    /// Magnitude column `|X|` for `repet_foreground`; `None` when unwanted.
    repet: Option<Vec<Float>>,
    /// Σ|X|² of the low, mid and high band for `bar_levels` and `structure`; zeros when
    /// unwanted.
    band_power: [f64; 3],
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
    /// Per frame; empty without `dissonance`.
    pub(crate) dissonance_frames: Vec<Float>,
    pub(crate) hpss_percussive_ratio: Option<Float>,
    pub(crate) repet_foreground_ratio: Option<Float>,
    /// Per frame, Σ|X|² of the low, mid and high band; empty without `bar_levels` and `structure`.
    pub(crate) band_power: Vec<[f64; 3]>,
    /// Per frame, Σp² of the percussive part; empty without `bar_levels` and `structure`.
    pub(crate) percussive_power: Vec<f64>,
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
    let wants_dissonance = config.wants("dissonance");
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
    // `bar_levels` and `structure` read the percussive energy per frame of the same separation.
    let wants_bar_power = config.wants("bar_levels") || config.wants("structure");
    let wants_hpss = config.wants("hpss") || wants_bar_power;
    let (hpss_frames, hpss_bins) = hpss_kernel(sr, n_fft, hop_length);
    let mut hpss_stream = wants_hpss.then(|| HpssStream::new(n_bins, n_frames, hpss_frames));
    let wants_repet = config.wants("repet_foreground");
    let mut repet_stream =
        wants_repet.then(|| RepetStream::new(sr, n_fft, hop_length, n_bins, n_frames));

    let freqs_raw = tables.freqs.as_slice().unwrap();

    let bands = band_bins(freqs_raw);
    let mut band_power = Vec::new();
    let mut percussive_power = Vec::new();
    let tuning_bins = if wants_tuning {
        tuning_bin_range(sr, n_fft, n_bins)
    } else {
        (1, 1)
    };
    let fft_plan = fft::plan_forward(n_fft);

    struct FrameScratch {
        fft_in: Vec<Float>,
        fft_out: Vec<num_complex::Complex<Float>>,
        fft_scratch: Vec<num_complex::Complex<Float>>,
        power_col: Vec<Float>,
        mag_col: Vec<Float>,
        contrast_buf: Vec<Float>,
        peaks: FusedPeakScratch,
        tuning_buf: Vec<usize>,
        shape_buf: Vec<(f64, f64)>,
        irreg_buf: Vec<(Float, f64)>,
        diss_reach: Vec<Float>,
    }

    let make_scratch = || FrameScratch {
        fft_in: vec![0.0_f32; n_fft],
        fft_out: vec![num_complex::Complex::new(0.0, 0.0); n_bins],
        fft_scratch: fft_plan.make_scratch_vec(),
        power_col: vec![0.0_f32; n_bins],
        mag_col: vec![0.0_f32; n_bins],
        contrast_buf: Vec::new(),
        peaks: FusedPeakScratch::default(),
        tuning_buf: Vec::new(),
        shape_buf: Vec::new(),
        irreg_buf: Vec::new(),
        diss_reach: Vec::new(),
    };

    let compute_frame = |scratch: &mut FrameScratch, t: usize| -> FrameResult {
        let start = t * hop_length;
        for (dst, (&sample, &win)) in scratch
            .fft_in
            .iter_mut()
            .zip(y_padded[start..start + n_fft].iter().zip(win_raw))
        {
            *dst = sample * win;
        }
        fft_plan
            .process_with_scratch(
                &mut scratch.fft_in,
                &mut scratch.fft_out,
                &mut scratch.fft_scratch,
            )
            .expect("FFT failed");

        let (cent_den, centroid) = frame_power_mag_centroid(
            &scratch.fft_out,
            freqs_raw,
            &mut scratch.power_col,
            &mut scratch.mag_col,
        );

        let rms = frame_rms(y_padded, start, n_fft);

        let basics = if extended {
            frame_bandwidth_rolloff_flatness(
                freqs_raw,
                &scratch.mag_col,
                &scratch.power_col,
                centroid,
                cent_den,
            )
        } else {
            FrameSpectralBasics::default()
        };

        let spectral_shape = if wants_spectral_shape {
            let (skewness, kurtosis) = spectral_shape_moments(
                &scratch.mag_col,
                freqs_raw,
                centroid,
                cent_den,
                basics.bandwidth,
            )
            .unzip();
            [
                skewness,
                kurtosis,
                spectral_shape_slope_with_scratch(
                    &scratch.power_col,
                    &shape_bands,
                    &mut scratch.shape_buf,
                ),
                spectral_shape_decrease(&scratch.mag_col),
            ]
        } else {
            [None; 4]
        };

        let mut spectral_texture = [None; 3];
        let texture_norm = if wants_spectral_texture {
            spectral_texture_frame(&scratch.mag_col, cent_den).map(|f| {
                spectral_texture[0] = Some(f.crest);
                spectral_texture[1] = Some(f.entropy);
                f.p
            })
        } else {
            None
        };

        let tuning = if wants_tuning {
            tuning_frame(
                &scratch.mag_col,
                sr,
                n_fft,
                tuning_bins,
                &mut scratch.tuning_buf,
            )
        } else {
            [0.0; 3]
        };

        let band_power = if wants_bar_power {
            frame_band_power(&scratch.power_col, &bands)
        } else {
            [0.0; 3]
        };

        // Sparse mel projection into fixed stack array (zero per-frame heap alloc).
        let mut mel_col = [0.0_f32; N_MELS];
        for (dst, (start_bin, weights)) in mel_col.iter_mut().zip(&tables.sparse_mel) {
            let mut sum = 0.0_f32;
            for (&w, &p) in weights.iter().zip(&scratch.power_col[*start_bin..]) {
                sum += w * p;
            }
            *dst = sum;
        }

        // Sparse chroma projection
        let chroma_col = if extended {
            frame_chroma(
                tables.chroma_by_bin.as_ref(),
                &tables.sparse_chroma,
                &scratch.power_col,
            )
        } else {
            [0.0; 12]
        };

        let contrast_bands_out = if extended {
            frame_contrast(
                &tables.contrast_bands,
                &scratch.mag_col,
                cent_den,
                n_bins,
                &mut scratch.contrast_buf,
            )
        } else {
            [0.0; N_CONTRAST_BANDS + 1]
        };

        // --- Fused HPCP + dissonance (inline, sharing peak detection) ---
        let mut hpcp_col = [0.0_f32; 12];
        let mut frame_diss = 0.0_f32;
        if extended {
            let n_peaks = crate::tonal::fused_spectral_peaks_into(
                &scratch.mag_col,
                freqs_raw,
                n_bins,
                &mut scratch.peaks,
            );

            if wants_spectral_texture {
                spectral_texture[2] = spectral_texture_irregularity_with_scratch(
                    &scratch.peaks.peaks_freq,
                    &scratch.peaks.peaks_mag,
                    &mut scratch.irreg_buf,
                );
            }

            crate::tonal::fused_hpcp_add(
                &mut hpcp_col,
                n_peaks,
                &scratch.peaks.peaks_freq,
                &scratch.peaks.peaks_mag,
                tables.harmonic_weights,
            );

            if wants_dissonance {
                frame_diss = crate::tonal::dissonance_from_peaks_with_scratch(
                    &scratch.peaks.peaks_freq,
                    &scratch.peaks.peaks_mag,
                    &mut scratch.diss_reach,
                );
            }
        }

        FrameResult {
            mel_col,
            centroid,
            rms,
            bandwidth: basics.bandwidth,
            rolloff: basics.rolloff,
            flatness: basics.flatness,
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
                let percussive = hpss_median(&scratch.mag_col, hpss_bins);
                (scratch.mag_col.clone(), percussive)
            }),
            // Reuse `hpss`'s cloned magnitude column when both features run.
            repet: (wants_repet && !wants_hpss).then(|| scratch.mag_col.clone()),
            band_power,
        }
    };

    // Scatter frame results into arrays, in frame order. Accumulators run
    // across chunks so every sum adds in the same order as one pass.
    let mut dissonance_frames = Vec::new();
    let mut scatter_results = |base: usize,
                               frame_results: Vec<FrameResult>,
                               fluxes: Vec<Option<f64>>| {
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
                if wants_dissonance {
                    dissonance_frames.push(fr.dissonance);
                }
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
            if wants_bar_power {
                band_power.push(fr.band_power);
            }
            for (m, val) in fr.mel_col.into_iter().enumerate() {
                mel_spec[(m, t)] = val;
            }
        }
    };

    // Bounded chunks keep at most `frame_chunk` frame results (and their
    // normalized spectra) alive at once.
    let frame_chunk = frame_chunk.max(1);
    let mut seq_scratch = (n_frames < PARALLEL_THRESHOLD).then(make_scratch);
    let mut base = 0;
    while base < n_frames {
        let end = base.saturating_add(frame_chunk).min(n_frames);
        let mut frame_results: Vec<FrameResult> = if n_frames >= PARALLEL_THRESHOLD {
            (base..end)
                .into_par_iter()
                .map_init(make_scratch, |scratch, t| compute_frame(scratch, t))
                .collect()
        } else {
            let scratch = seq_scratch.as_mut().expect("sequential scratch initialized");
            (base..end).map(|t| compute_frame(scratch, t)).collect()
        };
        if let Some(stream) = repet_stream.as_mut() {
            for f in &mut frame_results {
                if let Some((mag, _)) = f.hpss.as_ref() {
                    stream.push_frame(mag);
                } else if let Some(mag) = f.repet.take() {
                    stream.push_frame(&mag);
                }
            }
        }
        // The median over time looks ahead: the stream holds each frame back
        // until its window is complete, across chunks and at the track's end.
        if let Some(stream) = hpss_stream.as_mut() {
            let columns = frame_results.iter_mut().filter_map(|f| f.hpss.take());
            let sums = stream.push(columns, n_frames >= PARALLEL_THRESHOLD);
            if wants_bar_power {
                percussive_power.extend(sums.into_iter().map(|(_, p)| p));
            }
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
            texture_prev = frame_results.last_mut().and_then(|f| f.texture_norm.take());
            fluxes
        } else {
            Vec::new()
        };
        scatter_results(base, frame_results, fluxes);
        base = end;
    }
    let hpss_percussive_ratio = hpss_stream
        .filter(|_| config.wants("hpss"))
        .map(|stream| stream.ratio());
    let repet_foreground_ratio = repet_stream.and_then(RepetStream::finish);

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
        dissonance_frames,
        hpss_percussive_ratio,
        repet_foreground_ratio,
        band_power,
        percussive_power,
    }
}
