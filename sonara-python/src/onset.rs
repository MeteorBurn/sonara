use crate::array::ArrayIn1;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;

use crate::error::IntoPyResult;
use sonara::onset as rs;

/// Detect onset events from a waveform or precomputed onset strength envelope.
///
/// Releases the GIL while running. Do not modify `y` or `onset_envelope` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "onset_detect", signature = (*, y=None, onset_envelope=None, sr=22050, hop_length=512, backtrack=false, delta=0.07, wait=0))]
#[allow(clippy::too_many_arguments)]
pub fn py_onset_detect(
    py: Python<'_>,
    y: Option<ArrayIn1<'_, f32>>,
    onset_envelope: Option<ArrayIn1<'_, f32>>,
    sr: u32,
    hop_length: usize,
    backtrack: bool,
    delta: f32,
    wait: usize,
) -> PyResult<Vec<usize>> {
    let yv = y.as_ref().map(|a| a.as_array());
    let ev = onset_envelope.as_ref().map(|a| a.as_array());
    py.detach(|| rs::onset_detect(yv, ev, sr, hop_length, backtrack, delta, wait))
        .into_pyresult()
}

/// Spectral-flux onset strength envelope with optional SuperFlux-style `max_size` and DC `detrend`.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "onset_strength", signature = (y, *, sr=22050, hop_length=512, lag=1, max_size=1, detrend=false))]
pub fn py_onset_strength<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    lag: usize,
    max_size: usize,
    detrend: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let y_view = y.as_array();
    let result = py
        .detach(|| rs::onset_strength_with_options(y_view, sr, hop_length, lag, max_size, detrend))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Multi-channel onset strength envelope `(1, n_frames)` with SuperFlux-style `max_size` and DC `detrend`.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "onset_strength_multi", signature = (y, *, sr=22050, hop_length=512, lag=1, max_size=1, detrend=false))]
pub fn py_onset_strength_multi<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    lag: usize,
    max_size: usize,
    detrend: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_array();
    let result = py
        .detach(|| {
            rs::onset_strength_multi_with_options(y_view, sr, hop_length, lag, max_size, detrend)
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Onset strength envelope using a selected detection method.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "onset_strength_method", signature = (y, *, sr=22050, hop_length=512, method="spectral_flux"))]
pub fn py_onset_strength_method<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let m = rs::OnsetMethod::from_str(method).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid onset method {method:?}; expected 'spectral_flux', 'energy', 'phase', or 'complex'"
        ))
    })?;
    let y_view = y.as_array();
    let result = py
        .detach(|| rs::onset_strength_method(y_view, sr, hop_length, m))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_onset_detect, m)?)?;
    m.add_function(wrap_pyfunction!(py_onset_strength, m)?)?;
    m.add_function(wrap_pyfunction!(py_onset_strength_multi, m)?)?;
    m.add_function(wrap_pyfunction!(py_onset_strength_method, m)?)?;
    Ok(())
}
