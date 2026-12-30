#![allow(non_snake_case)]

use crate::array::ArrayIn2;
use crate::error::IntoPyResult;
use crate::filters::parse_fmin_hz;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sonara::decompose as rs;
use sonara::filters::{self, FilterBankWindow};
use sonara::segment::DistanceMetric;

type PyArray2Pair<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);

fn parse_nn_metric(metric: &str) -> PyResult<DistanceMetric> {
    match metric.trim().to_ascii_lowercase().as_str() {
        "euclidean" => Ok(DistanceMetric::Euclidean),
        "sqeuclidean" => Ok(DistanceMetric::SqEuclidean),
        "cosine" => Ok(DistanceMetric::Cosine),
        _ => Err(PyValueError::new_err(format!(
            "invalid metric {metric:?}; expected 'euclidean', 'sqeuclidean', or 'cosine'"
        ))),
    }
}

/// Spectrogram-domain Harmonic-Percussive Source Separation (`sonara::decompose::hpss`).
///
/// Releases the GIL while running. Do not modify `S` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "hpss", signature = (S, *, kernel_size=31, margin=1.0, power=2.0))]
pub fn py_hpss<'py>(
    py: Python<'py>,
    S: ArrayIn2<'py, f32>,
    kernel_size: usize,
    margin: f32,
    power: f32,
) -> PyResult<PyArray2Pair<'py>> {
    let s_view = S.as_array();
    let (h, p) = py
        .detach(|| rs::hpss(s_view, kernel_size, margin, power))
        .into_pyresult()?;
    Ok((h.into_pyarray(py), p.into_pyarray(py)))
}

/// Non-negative Matrix Factorization (`V ≈ W @ H`, Frobenius multiplicative updates).
///
/// Releases the GIL while running. Do not modify `V` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "decompose_nmf", signature = (V, *, n_components=8, n_iter=200))]
pub fn py_decompose_nmf<'py>(
    py: Python<'py>,
    V: ArrayIn2<'py, f32>,
    n_components: usize,
    n_iter: usize,
) -> PyResult<PyArray2Pair<'py>> {
    let v_view = V.as_array();
    let (w, h) = py
        .detach(|| rs::decompose_nmf(v_view, n_components, n_iter))
        .into_pyresult()?;
    Ok((w.into_pyarray(py), h.into_pyarray(py)))
}

/// Pitch-informed Non-negative Matrix Factorization (`S ≈ W @ H`, Févotte & Idier 2011).
///
/// If `W` is `None`, constructs the initial basis via `pitch_basis(...)`. Supports
/// `beta_loss` in `{"frobenius", "kullback-leibler", "itakura-saito"}` with `f64` updates
/// and zero-safe shift `kappa = 1e-10`.
///
/// Releases the GIL while running. Do not modify `S` or `W` from another thread until
/// the call returns.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(name = "pitch_nmf", signature = (S, *, sr=22050.0, n_fft=None, W=None, n_pitches=84, fmin=None, bins_per_octave=12, tuning=0.0, n_residual=5, offset=1e-4, beta_loss="frobenius", fit=false, max_iter=200))]
pub fn py_pitch_nmf<'py>(
    py: Python<'py>,
    S: ArrayIn2<'py, f32>,
    sr: f32,
    n_fft: Option<usize>,
    W: Option<ArrayIn2<'py, f32>>,
    n_pitches: usize,
    fmin: Option<&Bound<'py, PyAny>>,
    bins_per_octave: usize,
    tuning: f32,
    n_residual: usize,
    offset: f32,
    beta_loss: &str,
    fit: bool,
    max_iter: usize,
) -> PyResult<PyArray2Pair<'py>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let loss = rs::BetaLoss::parse(beta_loss).into_pyresult()?;
    let s_view = S.as_array();
    let w_view = W.as_ref().map(|a| a.as_array());

    let (w_out, h_out) = py
        .detach(|| {
            if let Some(w_init) = w_view {
                rs::pitch_nmf(s_view, w_init, loss, fit, max_iter)
            } else {
                let n_fft_eff =
                    n_fft.unwrap_or_else(|| 2 * s_view.nrows().saturating_sub(1));
                let basis = filters::pitch_basis(
                    sr,
                    n_fft_eff,
                    n_pitches,
                    fmin_hz,
                    bins_per_octave,
                    tuning,
                    None,
                    None,
                    FilterBankWindow::Triangle,
                    n_residual,
                    None,
                    offset,
                    Some(2.0),
                )?;
                rs::pitch_nmf(s_view, basis.view(), loss, fit, max_iter)
            }
        })
        .into_pyresult()?;
    Ok((w_out.into_pyarray(py), h_out.into_pyarray(py)))
}

/// Nearest-neighbor spectrogram filter (REPET-SIM `aggregate="median"` and Non-Local Means
/// `aggregate="average"`).
///
/// Releases the GIL while running. Do not modify `S` or `rec` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "nn_filter", signature = (S, *, rec=None, aggregate="mean", k=None, width=1, metric="euclidean"))]
pub fn py_nn_filter<'py>(
    py: Python<'py>,
    S: ArrayIn2<'py, f32>,
    rec: Option<ArrayIn2<'py, f32>>,
    aggregate: &str,
    k: Option<usize>,
    width: usize,
    metric: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let agg = rs::NnAggregate::parse(aggregate).into_pyresult()?;
    let met = parse_nn_metric(metric)?;
    let s_view = S.as_array();
    let rec_view = rec.as_ref().map(|a| a.as_array());
    let out = py
        .detach(|| rs::nn_filter(s_view, rec_view, agg, k, width, met))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "decompose")?;
    sub.add_function(wrap_pyfunction!(py_hpss, &sub)?)?;
    sub.add_function(wrap_pyfunction!(py_decompose_nmf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(py_pitch_nmf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(py_nn_filter, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
