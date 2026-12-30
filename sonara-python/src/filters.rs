use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::IntoPyResult;
use sonara::filters as rs;
use sonara::types::WindowSpec;

/// Parse a `base` argument for `pitch_to_chroma`: integer `0..12` or pitch-class name (`"C"`, `"F#"`, `"Bb"`, ...).
fn parse_chroma_base(base: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(idx) = base.extract::<isize>() {
        if !(0..12).contains(&idx) {
            return Err(PyValueError::new_err(format!(
                "base must be in 0..12, got {idx}"
            )));
        }
        return Ok(idx as usize);
    }
    if let Ok(s) = base.extract::<String>() {
        let trimmed = s.trim();
        let mut chars = trimmed.chars();
        let letter = chars.next().ok_or_else(|| {
            PyValueError::new_err(format!("invalid base pitch class: {s:?}"))
        })?;
        let mut pc: i32 = match letter.to_ascii_uppercase() {
            'C' => 0,
            'D' => 2,
            'E' => 4,
            'F' => 5,
            'G' => 7,
            'A' => 9,
            'B' => 11,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "invalid base pitch class: {s:?}"
                )))
            }
        };
        for ch in chars {
            match ch {
                '#' | '♯' => pc += 1,
                'b' | '♭' => pc -= 1,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "invalid base pitch class: {s:?}"
                    )))
                }
            }
        }
        return Ok(pc.rem_euclid(12) as usize);
    }
    Err(PyValueError::new_err(
        "base must be an int in 0..12 or a pitch class name such as 'C' or 'F#'",
    ))
}

#[pyfunction]
#[pyo3(name = "mel", signature = (*, sr=22050.0, n_fft=2048, n_mels=128, fmin=0.0, fmax=0.0, htk=false, norm="slaney"))]
pub fn py_mel<'py>(
    py: Python<'py>,
    sr: f32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
    htk: bool,
    norm: &str,
) -> Bound<'py, PyArray2<f32>> {
    rs::mel(sr, n_fft, n_mels, fmin, fmax, htk, norm).into_pyarray(py)
}

#[pyfunction]
#[pyo3(name = "pitch_to_chroma", signature = (n_input, *, bins_per_octave=12, n_chroma=12, fmin=None, base=None))]
pub fn py_pitch_to_chroma<'py>(
    py: Python<'py>,
    n_input: usize,
    bins_per_octave: usize,
    n_chroma: usize,
    fmin: Option<f32>,
    base: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let base_idx = match base {
        Some(obj) => parse_chroma_base(obj)?,
        None => 0,
    };
    let fb = rs::pitch_to_chroma(n_input, bins_per_octave, n_chroma, fmin, base_idx)
        .into_pyresult()?;
    Ok(fb.into_pyarray(py))
}

/// Create an `n × n` Foote checkerboard kernel (`var=None` for boxcar).
#[pyfunction]
#[pyo3(name = "checkerboard_kernel", signature = (n, *, var=0.5, normalize=true))]
pub fn py_checkerboard_kernel<'py>(
    py: Python<'py>,
    n: usize,
    var: Option<f32>,
    normalize: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let k = py
        .detach(|| rs::checkerboard_kernel(n, var, normalize))
        .into_pyresult()?;
    Ok(k.into_pyarray(py))
}

/// Build an exact closed-form rotated diagonal filter kernel (`scipy.ndimage.rotate` order=5).
#[pyfunction]
#[pyo3(name = "diagonal_filter", signature = (window, n, *, slope=1.0, angle=None, zero_mean=false))]
pub fn py_diagonal_filter<'py>(
    py: Python<'py>,
    window: &str,
    n: usize,
    slope: f32,
    angle: Option<f32>,
    zero_mean: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let spec = WindowSpec::Named(window.to_string());
    let k = py
        .detach(|| rs::diagonal_filter(&spec, n, slope, angle, zero_mean))
        .into_pyresult()?;
    Ok(k.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_mel, m)?)?;
    m.add_function(wrap_pyfunction!(py_pitch_to_chroma, m)?)?;
    m.add_function(wrap_pyfunction!(py_checkerboard_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(py_diagonal_filter, m)?)?;
    Ok(())
}
