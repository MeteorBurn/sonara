#![allow(non_snake_case)]

use crate::array::{ArrayIn1, ArrayIn2};
use crate::error::IntoPyResult;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use sonara::segment as rs;
use sonara::types::WindowSpec;

/// Python `bandwidth` argument for `recurrence_matrix` / `cross_similarity`:
/// a named mode string or a positive scalar float.
#[derive(FromPyObject)]
pub(crate) enum BandwidthInput {
    Bool(bool),
    Str(String),
    Float(f32),
}

fn parse_convolve_mode(mode: &str) -> PyResult<rs::ConvolveMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "same" => Ok(rs::ConvolveMode::Same),
        "valid" => Ok(rs::ConvolveMode::Valid),
        "full" => Ok(rs::ConvolveMode::Full),
        _ => Err(PyValueError::new_err(format!(
            "invalid mode {mode:?}; expected 'same', 'valid', or 'full'"
        ))),
    }
}

fn parse_boundary_mode(boundary: &str, fillvalue: f32) -> PyResult<rs::BoundaryMode> {
    match boundary.trim().to_ascii_lowercase().as_str() {
        "fill" => Ok(rs::BoundaryMode::Fill(fillvalue)),
        "symm" => Ok(rs::BoundaryMode::Symm),
        "wrap" => Ok(rs::BoundaryMode::Wrap),
        _ => Err(PyValueError::new_err(format!(
            "invalid boundary {boundary:?}; expected 'fill', 'symm', or 'wrap'"
        ))),
    }
}

pub(crate) fn parse_metric(metric: &str) -> PyResult<rs::DistanceMetric> {
    match metric.trim().to_ascii_lowercase().as_str() {
        "euclidean" => Ok(rs::DistanceMetric::Euclidean),
        "sqeuclidean" => Ok(rs::DistanceMetric::SqEuclidean),
        "cosine" => Ok(rs::DistanceMetric::Cosine),
        _ => Err(PyValueError::new_err(format!(
            "invalid metric {metric:?}; expected 'euclidean', 'sqeuclidean', or 'cosine'"
        ))),
    }
}

fn parse_recurrence_mode(mode: &str) -> PyResult<rs::RecurrenceMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "connectivity" => Ok(rs::RecurrenceMode::Connectivity),
        "distance" => Ok(rs::RecurrenceMode::Distance),
        "affinity" => Ok(rs::RecurrenceMode::Affinity),
        _ => Err(PyValueError::new_err(format!(
            "invalid mode {mode:?}; expected 'connectivity', 'distance', or 'affinity'"
        ))),
    }
}

fn parse_bandwidth(bandwidth: Option<BandwidthInput>) -> PyResult<rs::BandwidthMode> {
    match bandwidth {
        None => Ok(rs::BandwidthMode::MedKScalar),
        Some(BandwidthInput::Bool(b)) => Err(PyValueError::new_err(format!(
            "invalid bandwidth {b:?}; expected a positive float or a mode string"
        ))),
        Some(BandwidthInput::Float(v)) => Ok(rs::BandwidthMode::Scalar(v)),
        Some(BandwidthInput::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "med_k_scalar" => Ok(rs::BandwidthMode::MedKScalar),
            "mean_k" => Ok(rs::BandwidthMode::MeanK),
            "gmean_k" => Ok(rs::BandwidthMode::GMeanK),
            "mean_k_avg" => Ok(rs::BandwidthMode::MeanKAvg),
            "gmean_k_avg" => Ok(rs::BandwidthMode::GMeanKAvg),
            "mean_k_avg_and_pair" => Ok(rs::BandwidthMode::MeanKAvgAndPair),
            _ => Err(PyValueError::new_err(format!(
                "invalid bandwidth {s:?}; expected a positive float or one of \
                 'med_k_scalar', 'mean_k', 'gmean_k', 'mean_k_avg', 'gmean_k_avg', 'mean_k_avg_and_pair'"
            ))),
        },
    }
}

/// Evaluate 2-D convolution strictly along diagonal `k` without allocating an `N × N` output.
///
/// Releases the GIL while running. Do not modify `x` or `kernel` from another
/// thread until the call returns.
#[pyfunction]
#[pyo3(name = "diagonal_convolve", signature = (x, kernel, *, k=0, mode="same", boundary="fill", fillvalue=0.0))]
pub fn py_diagonal_convolve<'py>(
    py: Python<'py>,
    x: ArrayIn2<'py, f32>,
    kernel: ArrayIn2<'py, f32>,
    k: isize,
    mode: &str,
    boundary: &str,
    fillvalue: f32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let conv_mode = parse_convolve_mode(mode)?;
    let bound_mode = parse_boundary_mode(boundary, fillvalue)?;
    let x_view = x.as_array();
    let k_view = kernel.as_array();
    let out = py
        .detach(|| rs::diagonal_convolve(x_view, k_view, k, conv_mode, bound_mode))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

/// Compute Foote's checkerboard structural novelty curve from a self-similarity matrix.
///
/// Releases the GIL while running. Do not modify `rec` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "recurrence_novelty", signature = (rec, *, kernel_size=33, var=0.5, mode="same", clip=true, exclude=true))]
pub fn py_recurrence_novelty<'py>(
    py: Python<'py>,
    rec: ArrayIn2<'py, f32>,
    kernel_size: usize,
    var: Option<f32>,
    mode: &str,
    clip: bool,
    exclude: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let conv_mode = parse_convolve_mode(mode)?;
    let view = rec.as_array();
    let out = py
        .detach(|| rs::recurrence_novelty(view, kernel_size, var, conv_mode, clip, exclude))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

/// Greedy temporally constrained 1-D Ward clustering into `k` contiguous segments.
///
/// Releases the GIL while running. Do not modify `data` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "agglomerative", signature = (data, k))]
pub fn py_agglomerative<'py>(
    py: Python<'py>,
    data: ArrayIn2<'py, f32>,
    k: usize,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let view = data.as_array();
    let bounds = py.detach(|| rs::agglomerative(view, k)).into_pyresult()?;
    Ok(bounds.into_pyarray(py))
}

/// Subdivide frame-bounded segments using greedy 1-D Ward clustering (`agglomerative`).
///
/// Releases the GIL while running. Do not modify `data` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "subsegment", signature = (data, frames, *, n_segments=4))]
pub fn py_subsegment<'py>(
    py: Python<'py>,
    data: ArrayIn2<'py, f32>,
    frames: ArrayIn1<'py, i64>,
    n_segments: usize,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let raw_frames = frames.as_array();
    let mut parsed = Vec::with_capacity(raw_frames.len());
    for &f in raw_frames.iter() {
        if f < 0 {
            return Err(PyValueError::new_err(format!(
                "frames: must be non-negative, got {f}"
            )));
        }
        parsed.push(f as usize);
    }
    let view = data.as_array();
    let bounds = py
        .detach(|| rs::subsegment(view, &parsed, n_segments))
        .into_pyresult()?;
    Ok(bounds.into_pyarray(py))
}

/// Build a column-oriented k-NN self-similarity / recurrence matrix.
///
/// Releases the GIL while running. Do not modify `data` from another thread
/// until the call returns.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(name = "recurrence_matrix", signature = (data, *, k=None, width=1, metric="euclidean", sym=false, mode="connectivity", bandwidth=None, include_self=false))]
pub fn py_recurrence_matrix<'py>(
    py: Python<'py>,
    data: ArrayIn2<'py, f32>,
    k: Option<usize>,
    width: usize,
    metric: &str,
    sym: bool,
    mode: &str,
    bandwidth: Option<BandwidthInput>,
    include_self: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let dist_metric = parse_metric(metric)?;
    let rec_mode = parse_recurrence_mode(mode)?;
    let bw = parse_bandwidth(bandwidth)?;
    let view = data.as_array();
    let out = py
        .detach(|| {
            rs::recurrence_matrix(
                view,
                k,
                width,
                dist_metric,
                sym,
                rec_mode,
                bw,
                include_self,
            )
        })
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

/// Build a column-oriented k-NN cross-similarity matrix of shape `(n_ref, n)`.
///
/// Releases the GIL while running. Do not modify `data` or `data_ref` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "cross_similarity", signature = (data, data_ref, *, k=None, metric="euclidean", mode="connectivity", bandwidth=None))]
pub fn py_cross_similarity<'py>(
    py: Python<'py>,
    data: ArrayIn2<'py, f32>,
    data_ref: ArrayIn2<'py, f32>,
    k: Option<usize>,
    metric: &str,
    mode: &str,
    bandwidth: Option<BandwidthInput>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let dist_metric = parse_metric(metric)?;
    let rec_mode = parse_recurrence_mode(mode)?;
    let bw = parse_bandwidth(bandwidth)?;
    let view = data.as_array();
    let ref_view = data_ref.as_array();
    let out = py
        .detach(|| rs::cross_similarity(view, ref_view, k, dist_metric, rec_mode, bw))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

/// Convert a square recurrence matrix to time-lag representation.
///
/// Releases the GIL while running. Do not modify `rec` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "recurrence_to_lag", signature = (rec, *, pad=true, axis=1))]
pub fn py_recurrence_to_lag<'py>(
    py: Python<'py>,
    rec: ArrayIn2<'py, f32>,
    pad: bool,
    axis: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = rec.as_array();
    let out = py
        .detach(|| rs::recurrence_to_lag(view, pad, axis))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

/// Convert a time-lag matrix back to a square recurrence matrix.
///
/// Releases the GIL while running. Do not modify `lag` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "lag_to_recurrence", signature = (lag, *, axis=1))]
pub fn py_lag_to_recurrence<'py>(
    py: Python<'py>,
    lag: ArrayIn2<'py, f32>,
    axis: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = lag.as_array();
    let out = py
        .detach(|| rs::lag_to_recurrence(view, axis))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

/// Apply a filter callable in time-lag coordinates and map back to time-time coordinates.
#[pyfunction]
#[pyo3(name = "timelag_filter", signature = (rec, func, *, pad=true))]
pub fn py_timelag_filter<'py>(
    py: Python<'py>,
    rec: ArrayIn2<'py, f32>,
    func: &Bound<'py, PyAny>,
    pad: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err("func must be callable"));
    }
    let view = rec.as_array();
    let lag = py
        .detach(|| rs::recurrence_to_lag(view, pad, 1))
        .into_pyresult()?;
    let lag_py = lag.into_pyarray(py);
    let filtered_py = func.call1((lag_py,))?;
    let filtered_arr: ArrayIn2<'py, f32> = filtered_py.extract()?;
    let filtered_view = filtered_arr.as_array();
    let out = py
        .detach(|| rs::lag_to_recurrence(filtered_view, 1))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

/// Multi-angle diagonal path enhancement on a similarity or recurrence matrix.
///
/// Releases the GIL while running. Do not modify `R` from another thread until
/// the call returns.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(name = "path_enhance", signature = (R, n, *, window="hann", max_ratio=2.0, min_ratio=None, n_filters=7, zero_mean=false, clip=true))]
pub fn py_path_enhance<'py>(
    py: Python<'py>,
    R: ArrayIn2<'py, f32>,
    n: usize,
    window: &str,
    max_ratio: f32,
    min_ratio: Option<f32>,
    n_filters: usize,
    zero_mean: bool,
    clip: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let spec = WindowSpec::Named(window.to_string());
    let view = R.as_array();
    let out = py
        .detach(|| {
            rs::path_enhance(
                view, n, &spec, max_ratio, min_ratio, n_filters, zero_mean, clip,
            )
        })
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_diagonal_convolve, m)?)?;
    m.add_function(wrap_pyfunction!(py_recurrence_novelty, m)?)?;
    m.add_function(wrap_pyfunction!(py_agglomerative, m)?)?;
    m.add_function(wrap_pyfunction!(py_subsegment, m)?)?;
    m.add_function(wrap_pyfunction!(py_recurrence_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(py_cross_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(py_recurrence_to_lag, m)?)?;
    m.add_function(wrap_pyfunction!(py_lag_to_recurrence, m)?)?;
    m.add_function(wrap_pyfunction!(py_timelag_filter, m)?)?;
    m.add_function(wrap_pyfunction!(py_path_enhance, m)?)?;
    Ok(())
}
