use crate::array::{ArrayIn1, ArrayIn2};
use numpy::{Complex32, IntoPyArray, PyArray2};
use pyo3::prelude::*;

use crate::error::IntoPyResult;
use sonara::feature::rhythm as rs;

/// Compute the autocorrelation tempogram from a waveform or onset strength envelope.
///
/// Releases the GIL while running. Do not modify `y` or `onset_envelope` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "tempogram", signature = (*, y=None, onset_envelope=None, sr=22050, hop_length=512, win_length=384))]
pub fn py_tempogram<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    onset_envelope: Option<ArrayIn1<'py, f32>>,
    sr: u32,
    hop_length: usize,
    win_length: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let yv = y.as_ref().map(|a| a.as_array());
    let ev = onset_envelope.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::tempogram(yv, ev, sr, hop_length, win_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Compute the complex Fourier tempogram from a waveform or onset strength envelope.
///
/// Releases the GIL while running. Do not modify `y` or `onset_envelope` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "fourier_tempogram", signature = (*, y=None, onset_envelope=None, sr=22050, hop_length=512, win_length=384))]
pub fn py_fourier_tempogram<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    onset_envelope: Option<ArrayIn1<'py, f32>>,
    sr: u32,
    hop_length: usize,
    win_length: usize,
) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
    let yv = y.as_ref().map(|a| a.as_array());
    let ev = onset_envelope.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::fourier_tempogram(yv, ev, sr, hop_length, win_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Compute the hybrid tempogram combining Fourier and autocorrelation tempograms.
///
/// Releases the GIL while running. Do not modify `y` or `onset_envelope` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "hybrid_tempogram", signature = (*, y=None, onset_envelope=None, sr=22050, hop_length=512, win_length=384))]
pub fn py_hybrid_tempogram<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    onset_envelope: Option<ArrayIn1<'py, f32>>,
    sr: u32,
    hop_length: usize,
    win_length: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let yv = y.as_ref().map(|a| a.as_array());
    let ev = onset_envelope.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::hybrid_tempogram(yv, ev, sr, hop_length, win_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Compute tempogram ratio features (1x, 2x, 3x tempo strength per frame).
///
/// Releases the GIL while running. Do not modify `tempogram` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "tempogram_ratio", signature = (tempogram, *, sr=22050, hop_length=512))]
pub fn py_tempogram_ratio<'py>(
    py: Python<'py>,
    tempogram: ArrayIn2<'py, f32>,
    sr: u32,
    hop_length: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = tempogram.as_array();
    let result = py
        .detach(|| rs::tempogram_ratio(view, sr, hop_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Compute the metrogram from a waveform or onset strength envelope.
///
/// Releases the GIL while running. Do not modify `y` or `onset_envelope` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "metrogram", signature = (*, y=None, onset_envelope=None, sr=22050, hop_length=512, win_length=384))]
pub fn py_metrogram<'py>(
    py: Python<'py>,
    y: Option<ArrayIn1<'py, f32>>,
    onset_envelope: Option<ArrayIn1<'py, f32>>,
    sr: u32,
    hop_length: usize,
    win_length: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let yv = y.as_ref().map(|a| a.as_array());
    let ev = onset_envelope.as_ref().map(|a| a.as_array());
    let result = py
        .detach(|| rs::metrogram(yv, ev, sr, hop_length, win_length, None))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "detect_time_signature")]
pub fn py_detect_time_signature(metrogram: ArrayIn2<'_, f32>) -> (String, f32) {
    rs::detect_time_signature(metrogram.as_array(), None)
}

/// Estimate global tempo (BPM) from a waveform or onset strength envelope.
///
/// Releases the GIL while running. Do not modify `y` or `onset_envelope` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "tempo", signature = (*, y=None, onset_envelope=None, sr=22050, hop_length=512, start_bpm=120.0, max_tempo=320.0))]
pub fn py_tempo(
    py: Python<'_>,
    y: Option<ArrayIn1<'_, f32>>,
    onset_envelope: Option<ArrayIn1<'_, f32>>,
    sr: u32,
    hop_length: usize,
    start_bpm: f32,
    max_tempo: f32,
) -> PyResult<f32> {
    let yv = y.as_ref().map(|a| a.as_array());
    let ev = onset_envelope.as_ref().map(|a| a.as_array());
    py.detach(|| rs::tempo(yv, ev, sr, hop_length, start_bpm, max_tempo))
        .into_pyresult()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_tempogram, m)?)?;
    m.add_function(wrap_pyfunction!(py_fourier_tempogram, m)?)?;
    m.add_function(wrap_pyfunction!(py_hybrid_tempogram, m)?)?;
    m.add_function(wrap_pyfunction!(py_tempogram_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(py_metrogram, m)?)?;
    m.add_function(wrap_pyfunction!(py_detect_time_signature, m)?)?;
    m.add_function(wrap_pyfunction!(py_tempo, m)?)?;
    Ok(())
}
