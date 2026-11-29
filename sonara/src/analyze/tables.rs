//! The tables the fused pass reuses between calls: sparse mel and chroma filterbanks, FFT bin
//! frequencies, the padded window, the MFCC DCT matrix, the spectral contrast bands and the
//! HPCP harmonic weights.

use std::cell::RefCell;
use std::rc::Rc;

use ndarray::{s, Array1, Array2};

use crate::core::convert;
use crate::dsp::windows;
use crate::feature::contrast::N_CONTRAST_BANDS;
use crate::feature::mfcc::N_MFCC;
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

/// One cached set of tables with the key it was built for.
struct AnalysisCache {
    key: (u32, usize, usize), // (sr, n_fft, n_mels)
    tables: Rc<AnalysisTables>,
}

thread_local! {
    static ANALYSIS_CACHE: RefCell<Option<AnalysisCache>> = const { RefCell::new(None) };
}

thread_local! {
    // A canonical aggression pass commonly alternates between the caller's
    // rate and 22.05 kHz. Keep the established primary-cache hot path and one
    // secondary entry so neither table is rebuilt per track.
    static SECONDARY_ANALYSIS_CACHE: RefCell<Option<AnalysisCache>> = const { RefCell::new(None) };
}

/// The tables for one (sample rate, FFT size, mel count): built on first use and kept per
/// thread, with one more entry for a second rate.
pub(crate) fn analysis_tables(
    sr: u32,
    sr_f: Float,
    n_fft: usize,
    n_mels: usize,
    n_bins: usize,
) -> Rc<AnalysisTables> {
    let cache_key = (sr, n_fft, n_mels);

    ANALYSIS_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(ref c) = *cache {
            if c.key == cache_key {
                return Rc::clone(&c.tables);
            }
        }
        if let Some(tables) = SECONDARY_ANALYSIS_CACHE.with(|secondary| {
            let secondary = secondary.borrow();
            secondary
                .as_ref()
                .filter(|c| c.key == cache_key)
                .map(|c| Rc::clone(&c.tables))
        }) {
            return tables;
        }
        let mel_fb = filters::mel(sr_f, n_fft, n_mels, 0.0, sr_f / 2.0, false, "slaney");
        let sparse_mel: Vec<(usize, Vec<Float>)> = (0..n_mels)
            .map(|m| {
                let row = mel_fb.row(m);
                let first = row.iter().position(|&v| v > 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&v| v > 0.0).unwrap_or(0);
                if first > last {
                    (0, vec![])
                } else {
                    (first, row.slice(s![first..=last]).to_vec())
                }
            })
            .collect();
        let f = convert::fft_frequencies(sr_f, n_fft);
        let win = windows::get_window(&WindowSpec::Named("hann".into()), n_fft, true)
            .expect("hann window");
        let wp = utils::pad_center(win.view(), n_fft).expect("pad_center");

        // Sparse chroma filterbank
        let cfb = filters::chroma(sr_f, n_fft, 12, 0.0);
        let sparse_chroma: Vec<(usize, Vec<Float>)> = (0..12)
            .map(|c| {
                let row = cfb.row(c);
                let first = row.iter().position(|&v| v > 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&v| v > 0.0).unwrap_or(0);
                if first > last {
                    (0, vec![])
                } else {
                    (first, row.slice(s![first..=last]).to_vec())
                }
            })
            .collect();

        // Pre-computed DCT-II matrix (n_mfcc × n_mels)
        let dct_matrix = Array2::from_shape_fn((N_MFCC, n_mels), |(k, m)| {
            let norm = if k == 0 {
                (1.0 / n_mels as Float).sqrt()
            } else {
                (2.0 / n_mels as Float).sqrt()
            };
            norm * (std::f32::consts::PI * k as Float * (2 * m + 1) as Float
                / (2.0 * n_mels as Float))
                .cos()
        });

        // Spectral contrast band bin boundaries
        let fmin: Float = 200.0;
        let fmax = sr_f / 2.0;
        let freqs_slice = f.as_slice().unwrap();
        let mut band_edges = vec![fmin];
        for i in 1..=N_CONTRAST_BANDS {
            band_edges.push(fmin * (fmax / fmin).powf(i as Float / N_CONTRAST_BANDS as Float));
        }
        let contrast_bands: Vec<(usize, usize)> = (0..N_CONTRAST_BANDS)
            .map(|b| {
                let lo = band_edges[b];
                let hi = band_edges[b + 1];
                let start = freqs_slice.iter().position(|&freq| freq >= lo).unwrap_or(0);
                let end = freqs_slice
                    .iter()
                    .position(|&freq| freq >= hi)
                    .unwrap_or(n_bins);
                (start, end)
            })
            .collect();

        let harmonic_weights: [Float; N_HPCP_HARMONICS] =
            std::array::from_fn(|h| 1.0 / (h as Float + 1.0));

        let tables = Rc::new(AnalysisTables {
            sparse_mel,
            sparse_chroma,
            freqs: f,
            win_padded: wp,
            dct_matrix,
            contrast_bands,
            harmonic_weights,
        });
        let entry = AnalysisCache {
            key: cache_key,
            tables: Rc::clone(&tables),
        };
        if cache.is_some() {
            SECONDARY_ANALYSIS_CACHE.with(|secondary| {
                *secondary.borrow_mut() = Some(entry);
            });
        } else {
            *cache = Some(entry);
        }

        tables
    })
}
