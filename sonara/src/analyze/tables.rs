//! The cache of the tables the fused pass reuses between calls: sparse mel and chroma
//! filterbanks, FFT bin frequencies, the padded window, the MFCC DCT matrix, the spectral
//! contrast bands and the HPCP harmonic weights. The DCT matrix is built by `feature/mfcc.rs`,
//! the contrast bands by `feature/contrast.rs`, the sparse rows by `filters::sparse_rows`.

use std::sync::{Arc, RwLock};

use ndarray::{Array1, Array2};

use crate::core::convert;
use crate::dsp::windows;
use crate::feature::contrast::contrast_band_bins;
use crate::feature::mfcc::mfcc_dct_matrix;
use crate::filters;
use crate::tonal::N_HPCP_HARMONICS;
use crate::types::{Float, WindowSpec};
use crate::util::utils;

/// What [`analysis_tables`] returns: mel filterbank, sparse chroma, DCT matrix, and analysis
/// constants.
pub(crate) struct AnalysisTables {
    /// Mel filterbank rows: the first non-zero bin and the weights from it on.
    pub(crate) sparse_mel: Vec<(usize, Vec<Float>)>,
    /// Chroma filterbank rows: the first non-zero bin and the weights from it on.
    pub(crate) sparse_chroma: Vec<(usize, Vec<Float>)>,
    /// The weights of `sparse_chroma` bin by bin: the first bin and, from it on, the weights of
    /// the 12 classes. `None` when the rows cover different bins: a zero weight added for a
    /// missing bin would turn an infinite power into NaN.
    pub(crate) chroma_by_bin: Option<(usize, Vec<[Float; 12]>)>,
    /// FFT bin center frequencies in Hz.
    pub(crate) freqs: Array1<Float>,
    /// Hann window padded to the FFT size.
    pub(crate) win_padded: Array1<Float>,
    /// Pre-computed DCT-II matrix (n_mfcc, n_mels) for fast MFCC.
    pub(crate) dct_matrix: Array2<Float>,
    /// Spectral contrast band boundaries (bin indices).
    pub(crate) contrast_bands: Vec<(usize, usize)>,
    /// HPCP harmonic weights: 1/(h+1).
    pub(crate) harmonic_weights: [Float; N_HPCP_HARMONICS],
}

type TablesCacheKey = (u32, usize, usize); // (sr, n_fft, n_mels)
const TABLES_CACHE_CAP: usize = 16;

/// Process-wide cache of immutable analysis tables shared across all threads
/// (including rayon workers in `analyze_batch`), avoiding per-worker rebuilds.
static ANALYSIS_TABLES_CACHE: RwLock<Vec<(TablesCacheKey, Arc<AnalysisTables>)>> =
    RwLock::new(Vec::new());

/// The tables for one (sample rate, FFT size, mel count): built once per
/// process and shared via `Arc`.
pub(crate) fn analysis_tables(
    sr: u32,
    sr_f: Float,
    n_fft: usize,
    n_mels: usize,
    n_bins: usize,
) -> Arc<AnalysisTables> {
    let cache_key = (sr, n_fft, n_mels);

    if let Some(tables) = ANALYSIS_TABLES_CACHE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(k, _)| *k == cache_key)
        .map(|(_, t)| Arc::clone(t))
    {
        return tables;
    }

    let mel_fb = filters::mel(sr_f, n_fft, n_mels, 0.0, sr_f / 2.0, false, "slaney");
    let sparse_mel = filters::sparse_rows(mel_fb.view());
    let f = convert::fft_frequencies(sr_f, n_fft);
    let win = windows::get_window(&WindowSpec::Named("hann".into()), n_fft, true)
        .expect("hann window");
    let wp = utils::pad_center(win.view(), n_fft).expect("pad_center");

    // Sparse chroma filterbank
    let cfb = filters::chroma(sr_f, n_fft, 12, 0.0);
    let sparse_chroma = filters::sparse_rows(cfb.view());
    let (first_bin, n_weights) = (sparse_chroma[0].0, sparse_chroma[0].1.len());
    let chroma_by_bin = sparse_chroma
        .iter()
        .all(|(first, weights)| *first == first_bin && weights.len() == n_weights)
        .then(|| {
            let bins = (0..n_weights)
                .map(|k| std::array::from_fn(|c| sparse_chroma[c].1[k]))
                .collect();
            (first_bin, bins)
        });

    // Pre-computed DCT-II matrix (n_mfcc × n_mels)
    let dct_matrix = mfcc_dct_matrix(n_mels);

    // Spectral contrast band bin boundaries
    let contrast_bands = contrast_band_bins(f.as_slice().unwrap(), sr_f, n_bins);

    let harmonic_weights: [Float; N_HPCP_HARMONICS] =
        std::array::from_fn(|h| 1.0 / (h as Float + 1.0));

    let tables = Arc::new(AnalysisTables {
        sparse_mel,
        sparse_chroma,
        chroma_by_bin,
        freqs: f,
        win_padded: wp,
        dct_matrix,
        contrast_bands,
        harmonic_weights,
    });

    let mut guard = ANALYSIS_TABLES_CACHE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == cache_key) {
        return Arc::clone(existing);
    }
    if guard.len() >= TABLES_CACHE_CAP {
        guard.remove(0);
    }
    guard.push((cache_key, Arc::clone(&tables)));
    tables
}
