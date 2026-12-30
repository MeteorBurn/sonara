use crate::array::ArrayIn2;
use crate::error::IntoPyResult;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sonara::feature::utils as rs;

fn parse_delta_mode(mode: &str) -> PyResult<rs::DeltaMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "interp" => Ok(rs::DeltaMode::Interp),
        "nearest" => Ok(rs::DeltaMode::Nearest),
        "mirror" => Ok(rs::DeltaMode::Mirror),
        "constant" => Ok(rs::DeltaMode::Constant),
        "wrap" => Ok(rs::DeltaMode::Wrap),
        _ => Err(PyValueError::new_err(format!(
            "invalid mode {mode:?}; expected 'interp', 'nearest', 'mirror', 'constant', or 'wrap'"
        ))),
    }
}

fn parse_stack_pad_mode(mode: &str, constant_value: f32) -> PyResult<rs::StackPadMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "constant" => Ok(rs::StackPadMode::Constant(constant_value)),
        "edge" => Ok(rs::StackPadMode::Edge),
        "reflect" => Ok(rs::StackPadMode::Reflect),
        _ => Err(PyValueError::new_err(format!(
            "invalid mode {mode:?}; expected 'constant', 'edge', or 'reflect'"
        ))),
    }
}

/// Compute Savitzky–Golay local temporal derivatives along the frame axis.
///
/// Releases the GIL while running. Do not modify `data` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "delta", signature = (data, *, width=9, order=1, polyorder=None, mode="interp"))]
pub fn py_delta<'py>(
    py: Python<'py>,
    data: ArrayIn2<'py, f32>,
    width: usize,
    order: usize,
    polyorder: Option<usize>,
    mode: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let delta_mode = parse_delta_mode(mode)?;
    let view = data.as_array();
    let result = py
        .detach(|| rs::delta(view, width, order, polyorder, delta_mode))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Concatenate time-delayed copies of a feature matrix along the feature axis.
///
/// Releases the GIL while running. Do not modify `data` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "stack_memory", signature = (data, *, n_steps=2, delay=1, mode="constant", constant_value=0.0))]
pub fn py_stack_memory<'py>(
    py: Python<'py>,
    data: ArrayIn2<'py, f32>,
    n_steps: usize,
    delay: isize,
    mode: &str,
    constant_value: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let pad_mode = parse_stack_pad_mode(mode, constant_value)?;
    let view = data.as_array();
    let result = py
        .detach(|| rs::stack_memory(view, n_steps, delay, pad_mode))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_delta, m)?)?;
    m.add_function(wrap_pyfunction!(py_stack_memory, m)?)?;
    Ok(())
}
