use crate::array::ArrayIn2;
use crate::error::IntoPyResult;
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

use sonara::util::utils as rs;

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
    m.add_function(wrap_pyfunction!(py_shear, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fill_off_diagonal, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
