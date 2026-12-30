use crate::array::ArrayIn1;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::error::IntoPyResult;
use sonara::beat as rs;

/// Dynamic programming beat tracker.
///
/// Releases the GIL while running. Do not modify `y` or `onset_envelope` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "beat_track", signature = (*, y=None, onset_envelope=None, sr=22050, hop_length=512, start_bpm=120.0, tightness=100.0, trim=true, bpm_min=None, bpm_max=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_beat_track(
    py: Python<'_>,
    y: Option<ArrayIn1<'_, f32>>,
    onset_envelope: Option<ArrayIn1<'_, f32>>,
    sr: u32,
    hop_length: usize,
    start_bpm: f32,
    tightness: f32,
    trim: bool,
    bpm_min: Option<f32>,
    bpm_max: Option<f32>,
) -> PyResult<(f32, Vec<usize>)> {
    let yv = y.as_ref().map(|a| a.as_array());
    let ev = onset_envelope.as_ref().map(|a| a.as_array());
    py.detach(|| {
        rs::beat_track_with_bpm_range(
            yv, ev, sr, hop_length, start_bpm, tightness, trim, bpm_min, bpm_max,
        )
    })
    .into_pyresult()
}

#[pyfunction]
#[pyo3(name = "tempo_curve", signature = (beat_frames, *, sr=22050, hop_length=512, smooth=None))]
pub fn py_tempo_curve(
    beat_frames: Vec<usize>,
    sr: u32,
    hop_length: usize,
    smooth: Option<usize>,
) -> PyResult<Vec<f32>> {
    rs::tempo_curve(&beat_frames, sr, hop_length, smooth).into_pyresult()
}

#[pyfunction]
#[pyo3(name = "tempo_variability")]
pub fn py_tempo_variability(tempo_curve: Vec<f32>) -> f32 {
    rs::tempo_variability(&tempo_curve)
}

/// Predominant Local Pulse (PLP) curve for local tempo / pulse tracking.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "plp", signature = (y, *, sr=22050, hop_length=512, tempo_min=30.0, tempo_max=300.0))]
pub fn py_plp<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    tempo_min: f32,
    tempo_max: f32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let view = y.as_array();
    let curve = py
        .detach(|| rs::plp(view, sr, hop_length, tempo_min, tempo_max))
        .into_pyresult()?;
    Ok(curve.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_beat_track, m)?)?;
    m.add_function(wrap_pyfunction!(py_tempo_curve, m)?)?;
    m.add_function(wrap_pyfunction!(py_tempo_variability, m)?)?;
    m.add_function(wrap_pyfunction!(py_plp, m)?)?;
    Ok(())
}
