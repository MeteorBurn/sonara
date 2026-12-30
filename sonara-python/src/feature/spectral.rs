#![allow(non_snake_case)]

use crate::array::{ArrayIn1, ArrayIn2};
use crate::core::spectrum::{parse_vqt_intervals, OwnedVqtIntervals};
use crate::filters::{parse_filterbank_norm, parse_fmin_hz};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::IntoPyResult;
use sonara::feature::spectral as rs;
use sonara::filters::FilterBankWindow;

/// Python `norm` argument for chromagrams (`None`, `1`, `2`, `float('inf')`, or string).
#[derive(FromPyObject)]
pub(crate) enum NormInput {
    Bool(bool),
    Str(String),
    Float(f64),
}

fn parse_chroma_norm(norm: Option<NormInput>) -> PyResult<rs::ChromaNorm> {
    match norm {
        None => Ok(rs::ChromaNorm::None),
        Some(NormInput::Bool(b)) => Err(PyValueError::new_err(format!(
            "invalid norm {b:?}; expected None, 1, 2, float('inf'), or 'l1'/'l2'/'inf'/'none'"
        ))),
        Some(NormInput::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(rs::ChromaNorm::None),
            "1" | "l1" => Ok(rs::ChromaNorm::L1),
            "2" | "l2" => Ok(rs::ChromaNorm::L2),
            "inf" | "linf" | "l_inf" | "max" => Ok(rs::ChromaNorm::LInf),
            _ => Err(PyValueError::new_err(format!(
                "invalid norm {s:?}; expected None, 1, 2, float('inf'), or 'l1'/'l2'/'inf'/'none'"
            ))),
        },
        Some(NormInput::Float(v)) => {
            if v.is_infinite() && v.is_sign_positive() {
                Ok(rs::ChromaNorm::LInf)
            } else if v == 1.0 {
                Ok(rs::ChromaNorm::L1)
            } else if v == 2.0 {
                Ok(rs::ChromaNorm::L2)
            } else {
                Err(PyValueError::new_err(format!(
                    "invalid norm {v}; expected None, 1, 2, float('inf'), or 'l1'/'l2'/'inf'/'none'"
                )))
            }
        }
    }
}

/// Mel-scaled spectrogram.
///
/// Releases the GIL while running. Do not modify `y` or `S` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "melspectrogram", signature = (*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512, n_mels=128, fmin=0.0, fmax=0.0, power=2.0))]
pub fn py_melspectrogram<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    S: Option<ArrayIn2<'py, f32>>,
    sr: f32,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
    power: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_ref().map(|a| a.as_array());
    let s_view = S.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| {
            rs::melspectrogram(
                y_view, s_view, sr, n_fft, hop_length, n_mels, fmin, fmax, power,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Mel-frequency cepstral coefficients (MFCCs).
///
/// Releases the GIL while running. Do not modify `y` or `S` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "mfcc", signature = (*, y=None, S=None, sr=22050.0, n_mfcc=20, n_fft=2048, hop_length=512, n_mels=128, fmin=0.0, fmax=0.0))]
pub fn py_mfcc<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    S: Option<ArrayIn2<'py, f32>>,
    sr: f32,
    n_mfcc: usize,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_ref().map(|a| a.as_array());
    let s_view = S.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| {
            rs::mfcc(
                y_view, s_view, sr, n_mfcc, n_fft, hop_length, n_mels, fmin, fmax,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Chromagram from a waveform or power spectrogram.
///
/// Releases the GIL while running. Do not modify `y` or `S` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "chroma_stft", signature = (*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512, n_chroma=12, tuning=0.0))]
pub fn py_chroma_stft<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    S: Option<ArrayIn2<'py, f32>>,
    sr: f32,
    n_fft: usize,
    hop_length: usize,
    n_chroma: usize,
    tuning: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_ref().map(|a| a.as_array());
    let s_view = S.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::chroma_stft(y_view, s_view, sr, n_fft, hop_length, n_chroma, tuning))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Spectral centroid per frame.
///
/// Releases the GIL while running. Do not modify `y` or `S` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "spectral_centroid", signature = (*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512))]
pub fn py_spectral_centroid<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    S: Option<ArrayIn2<'py, f32>>,
    sr: f32,
    n_fft: usize,
    hop_length: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_ref().map(|a| a.as_array());
    let s_view = S.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::spectral_centroid(y_view, s_view, sr, n_fft, hop_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Root-mean-square energy per frame.
///
/// Releases the GIL while running. Do not modify `y` or `S` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "rms", signature = (*, y=None, S=None, frame_length=2048, hop_length=512))]
pub fn py_rms<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    S: Option<ArrayIn2<'py, f32>>,
    frame_length: usize,
    hop_length: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_ref().map(|a| a.as_array());
    let s_view = S.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::rms(y_view, s_view, frame_length, hop_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Constant-Q chromagram from mono audio or a precomputed CQT magnitude matrix.
///
/// Releases the GIL while running. Do not modify `y` or `C` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "chroma_cqt", signature = (*, y=None, C=None, sr=22050, hop_length=512, fmin=None, n_chroma=12, n_octaves=7, bins_per_octave=36, tuning=0.0, threshold=0.0, norm=Some(NormInput::Float(f64::INFINITY))))]
#[allow(clippy::too_many_arguments)]
pub fn py_chroma_cqt<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    C: Option<ArrayIn2<'py, f32>>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    n_chroma: usize,
    n_octaves: usize,
    bins_per_octave: usize,
    tuning: f32,
    threshold: f32,
    norm: Option<NormInput>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let norm = parse_chroma_norm(norm)?;
    let y_view = y.as_ref().map(|a| a.as_array());
    let c_view = C.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| {
            rs::chroma_cqt(
                y_view,
                c_view,
                sr,
                hop_length,
                fmin,
                n_chroma,
                n_octaves,
                bins_per_octave,
                tuning,
                threshold,
                norm,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// CENS (Chroma Energy Normalized Statistics) chromagram.
///
/// Releases the GIL while running. Do not modify `y` or `C` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "chroma_cens", signature = (*, y=None, C=None, sr=22050, hop_length=512, fmin=None, n_chroma=12, n_octaves=7, bins_per_octave=36, tuning=0.0, win_len_smooth=Some(41), norm=Some(NormInput::Float(2.0))))]
#[allow(clippy::too_many_arguments)]
pub fn py_chroma_cens<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    C: Option<ArrayIn2<'py, f32>>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    n_chroma: usize,
    n_octaves: usize,
    bins_per_octave: usize,
    tuning: f32,
    win_len_smooth: Option<usize>,
    norm: Option<NormInput>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let norm = parse_chroma_norm(norm)?;
    let y_view = y.as_ref().map(|a| a.as_array());
    let c_view = C.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| {
            rs::chroma_cens(
                y_view,
                c_view,
                sr,
                hop_length,
                fmin,
                n_chroma,
                n_octaves,
                bins_per_octave,
                tuning,
                win_len_smooth,
                norm,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Variable-Q chromagram supporting non-equal-temperament intervals.
///
/// Releases the GIL while running. Do not modify `y` or `V` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "chroma_vqt", signature = (*, y=None, V=None, sr=22050, hop_length=512, fmin=None, intervals, n_octaves=7, bins_per_octave=None, gamma=0.0, tuning=0.0, threshold=0.0, norm=Some(NormInput::Float(f64::INFINITY))))]
#[allow(clippy::too_many_arguments)]
pub fn py_chroma_vqt<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    V: Option<ArrayIn2<'py, f32>>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    intervals: &Bound<'py, PyAny>,
    n_octaves: usize,
    bins_per_octave: Option<usize>,
    gamma: f32,
    tuning: f32,
    threshold: f32,
    norm: Option<NormInput>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let parsed_intervals = parse_vqt_intervals(intervals)?;
    let bpo = bins_per_octave.unwrap_or_else(|| parsed_intervals.default_bins_per_octave());
    let norm = parse_chroma_norm(norm)?;
    let y_view = y.as_ref().map(|a| a.as_array());
    let v_view = V.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| {
            rs::chroma_vqt(
                y_view,
                v_view,
                sr,
                hop_length,
                fmin,
                n_octaves,
                bpo,
                gamma,
                tuning,
                parsed_intervals.as_ref(),
                threshold,
                norm,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Tonnetz (6-dimensional tonal centroid features).
///
/// Releases the GIL while running. Do not modify `y` or `chroma` from another
/// thread until the call returns.
#[pyfunction]
#[pyo3(name = "tonnetz", signature = (*, y=None, chroma=None, sr=22050, hop_length=512))]
pub fn py_tonnetz<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    chroma: Option<ArrayIn2<'py, f32>>,
    sr: u32,
    hop_length: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_ref().map(|a| a.as_array());
    let chroma_view = chroma.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::tonnetz(y_view, chroma_view, sr, hop_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Logarithmic-frequency spectrogram (`librosa.feature.logfrequency_spectrogram`).
///
/// `tuning=None` estimates the tuning offset from `y`; with `S` alone it raises `ValueError`, so
/// pass a number such as `0.0`.
///
/// Releases the GIL while running. Do not modify `y` or `S` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "logfrequency_spectrogram", signature = (*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512, power=2.0, n_bins=None, bins_per_octave=12, fmin=None, tuning=Some(0.0), filter_window="triangle", norm=Some(NormInput::Str("slaney".to_string()))))]
#[allow(clippy::too_many_arguments)]
pub fn py_logfrequency_spectrogram<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    S: Option<ArrayIn2<'py, f32>>,
    sr: f32,
    n_fft: usize,
    hop_length: usize,
    power: f32,
    n_bins: Option<usize>,
    bins_per_octave: usize,
    fmin: Option<&Bound<'py, PyAny>>,
    tuning: Option<f32>,
    filter_window: Option<&str>,
    norm: Option<NormInput>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let win = match filter_window {
        None => FilterBankWindow::Boxcar,
        Some(s) => FilterBankWindow::parse(s).into_pyresult()?,
    };
    let nrm = parse_fb_norm_input(norm)?;
    let y_view = y.as_ref().map(|a| a.as_array());
    let s_view = S.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| {
            rs::logfrequency_spectrogram(
                y_view,
                s_view,
                sr,
                n_fft,
                hop_length,
                power,
                n_bins,
                bins_per_octave,
                fmin_hz,
                tuning,
                win,
                nrm,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Musical pitch-anchored spectrogram (`librosa.feature.pitch_spectrogram`).
///
/// With equal temperament, `tuning=None` estimates the tuning offset from `y`; with `S` alone it
/// raises `ValueError`, so pass a number such as `0.0`.
///
/// Releases the GIL while running. Do not modify `y` or `S` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "pitch_spectrogram", signature = (*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512, power=2.0, n_pitches=128, fmin=None, intervals=None, bins_per_octave=None, tuning=Some(0.0), filter_window=None, norm=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_pitch_spectrogram<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    S: Option<ArrayIn2<'py, f32>>,
    sr: f32,
    n_fft: usize,
    hop_length: usize,
    power: f32,
    n_pitches: usize,
    fmin: Option<&Bound<'py, PyAny>>,
    intervals: Option<&Bound<'py, PyAny>>,
    bins_per_octave: Option<usize>,
    tuning: Option<f32>,
    filter_window: Option<&str>,
    norm: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let parsed_intervals = match intervals {
        Some(obj) if !obj.is_none() => parse_vqt_intervals(obj)?,
        _ => OwnedVqtIntervals::Equal,
    };
    let bpo = bins_per_octave.unwrap_or_else(|| parsed_intervals.default_bins_per_octave());
    let win = match filter_window {
        None => FilterBankWindow::Boxcar,
        Some(s) => FilterBankWindow::parse(s).into_pyresult()?,
    };
    let nrm = parse_filterbank_norm(norm)?;
    let y_view = y.as_ref().map(|a| a.as_array());
    let s_view = S.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| {
            rs::pitch_spectrogram(
                y_view,
                s_view,
                sr,
                n_fft,
                hop_length,
                power,
                n_pitches,
                fmin_hz,
                parsed_intervals.as_ref(),
                bpo,
                tuning,
                win,
                nrm,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

pub(crate) fn parse_fb_norm_input(
    norm: Option<NormInput>,
) -> PyResult<sonara::filters::FilterBankNorm> {
    match norm {
        None => Ok(sonara::filters::FilterBankNorm::None),
        Some(NormInput::Bool(_)) => Err(PyValueError::new_err(
            "norm must be None, 'slaney', or a positive float / inf, not bool",
        )),
        Some(NormInput::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(sonara::filters::FilterBankNorm::None),
            "slaney" => Ok(sonara::filters::FilterBankNorm::Slaney),
            "1" | "l1" => Ok(sonara::filters::FilterBankNorm::Lp(1.0)),
            "2" | "l2" => Ok(sonara::filters::FilterBankNorm::Lp(2.0)),
            "inf" | "linf" | "l_inf" | "max" => {
                Ok(sonara::filters::FilterBankNorm::Lp(f64::INFINITY))
            }
            _ => Err(PyValueError::new_err(format!(
                "invalid norm {s:?}; expected None, 'slaney', or a positive number / inf"
            ))),
        },
        Some(NormInput::Float(p)) => Ok(sonara::filters::FilterBankNorm::Lp(p)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_melspectrogram, m)?)?;
    m.add_function(wrap_pyfunction!(py_mfcc, m)?)?;
    m.add_function(wrap_pyfunction!(py_chroma_stft, m)?)?;
    m.add_function(wrap_pyfunction!(py_chroma_cqt, m)?)?;
    m.add_function(wrap_pyfunction!(py_chroma_cens, m)?)?;
    m.add_function(wrap_pyfunction!(py_chroma_vqt, m)?)?;
    m.add_function(wrap_pyfunction!(py_tonnetz, m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_centroid, m)?)?;
    m.add_function(wrap_pyfunction!(py_rms, m)?)?;
    m.add_function(wrap_pyfunction!(py_logfrequency_spectrogram, m)?)?;
    m.add_function(wrap_pyfunction!(py_pitch_spectrogram, m)?)?;
    Ok(())
}
