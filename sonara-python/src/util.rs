use crate::array::{ArrayIn1, ArrayIn2};
use crate::error::IntoPyResult;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sonara::util::utils as rs;

fn parse_peak_pick_method(method: &str) -> PyResult<rs::PeakPickMethod> {
    match method.trim().to_ascii_lowercase().as_str() {
        "greedy" => Ok(rs::PeakPickMethod::Greedy),
        "dp_count" => Ok(rs::PeakPickMethod::DpCount),
        "dp_value" => Ok(rs::PeakPickMethod::DpValue),
        _ => Err(PyValueError::new_err(format!(
            "invalid method {method:?}; expected 'greedy', 'dp_count', or 'dp_value'"
        ))),
    }
}

/// Select local peaks from a 1-D curve using greedy or dynamic-programming (`dp_count`, `dp_value`) optimization.
///
/// Uses inclusive windows `[n - pre, n + post]` and spacing `max(wait, 1)` across all methods.
/// Releases the GIL while running. Do not modify `x` from another thread until
/// the call returns.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(name = "peak_pick", signature = (x, *, pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.5, wait=10, method="greedy"))]
pub fn py_peak_pick<'py>(
    py: Python<'py>,
    x: ArrayIn1<'py, f32>,
    pre_max: usize,
    post_max: usize,
    pre_avg: usize,
    post_avg: usize,
    delta: f64,
    wait: usize,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let pick_method = parse_peak_pick_method(method)?;
    let view = x.as_array();
    let peaks = py
        .detach(|| {
            rs::peak_pick_with_method(
                view,
                pre_max,
                post_max,
                pre_avg,
                post_avg,
                delta,
                wait,
                pick_method,
            )
        })
        .into_pyresult()?;
    Ok(peaks.into_pyarray(py))
}

/// Cyclic shear of a 2-D matrix along rows (`axis=0`) or columns (`axis=1`).
///
/// Releases the GIL while running. Do not modify `x` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "shear", signature = (x, *, factor=-1, axis=1))]
pub fn py_shear<'py>(
    py: Python<'py>,
    x: ArrayIn2<'py, f32>,
    factor: isize,
    axis: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = x.as_array();
    let result = py
        .detach(|| rs::shear(view, factor, axis))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Fill entries outside an inclusive Sakoe–Chiba diagonal band.
///
/// Releases the GIL while running. Do not modify `x` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "fill_off_diagonal", signature = (x, *, radius=0.25, value=f32::INFINITY))]
pub fn py_fill_off_diagonal<'py>(
    py: Python<'py>,
    x: ArrayIn2<'py, f32>,
    radius: f32,
    value: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = x.as_array();
    let result = py
        .detach(|| rs::fill_off_diagonal(view, radius, value))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "util")?;
    m.add_function(wrap_pyfunction!(py_peak_pick, &m)?)?;
    m.add_function(wrap_pyfunction!(py_shear, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fill_off_diagonal, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
