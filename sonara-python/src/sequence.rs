#![allow(non_snake_case)]

use crate::array::{ArrayIn1, ArrayIn2};
use crate::error::IntoPyResult;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sonara::sequence as rs;

/// Python return pair `(matrix, path)` for `dtw` and `rqa`.
type PyAlignment<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<usize>>);

/// Convert a `(L, 2)` index pair slice into a NumPy `(L, 2)` `uintp` array.
fn pairs_to_pyarray<'py>(py: Python<'py>, pairs: &[(usize, usize)]) -> Bound<'py, PyArray2<usize>> {
    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for &(r, c) in pairs {
        flat.push(r);
        flat.push(c);
    }
    let arr = Array2::from_shape_vec((pairs.len(), 2), flat)
        .expect("flat length matches pairs.len() * 2");
    arr.into_pyarray(py)
}

/// Parse a 2-D `(L, 2)` integer array or sequence of `(r, c)` pairs into `Vec<(usize, usize)>`,
/// rejecting empty or negative inputs with `ValueError` naming `param`.
fn parse_index_pairs(obj: &Bound<'_, PyAny>, param: &str) -> PyResult<Vec<(usize, usize)>> {
    // Fast path: already a 2-D `uintp` array (e.g., returned by `dtw` or `rqa`).
    if let Ok(arr) = obj.cast::<PyArray2<usize>>() {
        let ro = arr.try_readonly()?;
        let view = ro.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "{param}: expected shape (L, 2), got {:?}",
                view.dim()
            )));
        }
        if view.nrows() == 0 {
            return Err(PyValueError::new_err(format!("{param}: must not be empty")));
        }
        let mut out = Vec::with_capacity(view.nrows());
        for row in view.rows() {
            out.push((row[0], row[1]));
        }
        return Ok(out);
    }
    // Fast path: 2-D signed integer array (`int64` / `int32`).
    if let Ok(arr) = obj.cast::<PyArray2<i64>>() {
        let ro = arr.try_readonly()?;
        let view = ro.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "{param}: expected shape (L, 2), got {:?}",
                view.dim()
            )));
        }
        if view.nrows() == 0 {
            return Err(PyValueError::new_err(format!("{param}: must not be empty")));
        }
        let mut out = Vec::with_capacity(view.nrows());
        for row in view.rows() {
            if row[0] < 0 || row[1] < 0 {
                return Err(PyValueError::new_err(format!(
                    "{param}: entries must be non-negative, got ({}, {})",
                    row[0], row[1]
                )));
            }
            out.push((row[0] as usize, row[1] as usize));
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.cast::<PyArray2<i32>>() {
        let ro = arr.try_readonly()?;
        let view = ro.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "{param}: expected shape (L, 2), got {:?}",
                view.dim()
            )));
        }
        if view.nrows() == 0 {
            return Err(PyValueError::new_err(format!("{param}: must not be empty")));
        }
        let mut out = Vec::with_capacity(view.nrows());
        for row in view.rows() {
            if row[0] < 0 || row[1] < 0 {
                return Err(PyValueError::new_err(format!(
                    "{param}: entries must be non-negative, got ({}, {})",
                    row[0], row[1]
                )));
            }
            out.push((row[0] as usize, row[1] as usize));
        }
        return Ok(out);
    }

    // Generic sequence of pairs (list of tuples, etc.).
    let iter = obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!(
            "{param}: expected a sequence of (row, col) integer pairs"
        ))
    })?;
    let mut out = Vec::new();
    for item in iter {
        let item = item?;
        let pair: Vec<isize> = item.extract().map_err(|_| {
            PyValueError::new_err(format!("{param}: each entry must be a 2-element integer pair"))
        })?;
        if pair.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "{param}: each entry must have length 2, got {}",
                pair.len()
            )));
        }
        if pair[0] < 0 || pair[1] < 0 {
            return Err(PyValueError::new_err(format!(
                "{param}: entries must be non-negative, got ({}, {})",
                pair[0], pair[1]
            )));
        }
        out.push((pair[0] as usize, pair[1] as usize));
    }
    if out.is_empty() {
        return Err(PyValueError::new_err(format!("{param}: must not be empty")));
    }
    Ok(out)
}

/// Dynamic Time Warping on a precomputed cost matrix `C`, returning `(D, wp)`.
///
/// The returned warping path `wp` has shape `(L, 2)` in start-to-end order.
/// Releases the GIL while running. Do not modify `C` from another thread until
/// the call returns.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(name = "dtw", signature = (C, *, step_sizes_sigma=None, weights_add=None, weights_mul=None, subseq=false, global_constraints=false, band_rad=0.25))]
pub fn py_dtw<'py>(
    py: Python<'py>,
    C: ArrayIn2<'py, f32>,
    step_sizes_sigma: Option<&Bound<'py, PyAny>>,
    weights_add: Option<ArrayIn1<'py, f32>>,
    weights_mul: Option<ArrayIn1<'py, f32>>,
    subseq: bool,
    global_constraints: bool,
    band_rad: f32,
) -> PyResult<PyAlignment<'py>> {
    let steps = match step_sizes_sigma {
        Some(obj) => Some(parse_index_pairs(obj, "step_sizes_sigma")?),
        None => None,
    };
    let wa: Option<Vec<f32>> = weights_add.map(|a| a.as_array().to_vec());
    let wm: Option<Vec<f32>> = weights_mul.map(|a| a.as_array().to_vec());
    let c_view = C.as_array();

    let (d, path) = py
        .detach(|| {
            rs::dtw_with_options(
                c_view,
                rs::DtwOptions {
                    step_sizes: steps.as_deref(),
                    weights_add: wa.as_deref(),
                    weights_mul: wm.as_deref(),
                    subseq,
                    global_constraints,
                    band_rad,
                },
            )
        })
        .into_pyresult()?;

    Ok((d.into_pyarray(py), pairs_to_pyarray(py, &path)))
}

/// Backtrack an optimal warping path from an accumulated cost matrix `D`.
///
/// Releases the GIL while running. Do not modify `D` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "dtw_backtracking", signature = (D, *, step_sizes_sigma=None))]
pub fn py_dtw_backtracking<'py>(
    py: Python<'py>,
    D: ArrayIn2<'py, f32>,
    step_sizes_sigma: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<usize>>> {
    let default_steps = [(1usize, 1usize), (0, 1), (1, 0)];
    let custom = match step_sizes_sigma {
        Some(obj) => Some(parse_index_pairs(obj, "step_sizes_sigma")?),
        None => None,
    };
    let steps: &[(usize, usize)] = custom.as_deref().unwrap_or(&default_steps);
    let d_view = D.as_array();
    let path = py
        .detach(|| rs::dtw_backtracking(d_view, steps))
        .into_pyresult()?;
    Ok(pairs_to_pyarray(py, &path))
}

/// Convert a warping path `(L, 2)` into a per-target-frame index mapping.
#[pyfunction]
#[pyo3(name = "path_to_steps", signature = (path, *, inverse=false))]
pub fn py_path_to_steps<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    inverse: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let pairs = parse_index_pairs(path, "path")?;
    let steps = py
        .detach(|| rs::path_to_steps(&pairs, inverse))
        .into_pyresult()?;
    Ok(steps.into_pyarray(py))
}

/// Recurrence Quantification Analysis (L / S / Q modes) with exact backtracking.
///
/// Releases the GIL while running. Do not modify `sim` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "rqa", signature = (sim, *, gap_onset=1.0, gap_extend=1.0, knight_moves=true, backtrack=true))]
pub fn py_rqa<'py>(
    py: Python<'py>,
    sim: ArrayIn2<'py, f32>,
    gap_onset: f32,
    gap_extend: f32,
    knight_moves: bool,
    backtrack: bool,
) -> PyResult<PyAlignment<'py>> {
    let view = sim.as_array();
    let (score, path) = py
        .detach(|| rs::rqa(view, gap_onset, gap_extend, knight_moves, backtrack))
        .into_pyresult()?;
    Ok((score.into_pyarray(py), pairs_to_pyarray(py, &path)))
}

/// Viterbi decoding for an HMM given log-likelihoods and log-transitions.
///
/// Releases the GIL while running. Do not modify input arrays from another
/// thread until the call returns.
#[pyfunction]
#[pyo3(name = "viterbi", signature = (log_prob, log_trans, *, log_init=None))]
pub fn py_viterbi<'py>(
    py: Python<'py>,
    log_prob: ArrayIn2<'py, f32>,
    log_trans: ArrayIn2<'py, f32>,
    log_init: Option<ArrayIn1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let p_view = log_prob.as_array();
    let t_view = log_trans.as_array();
    let i_view = log_init.as_ref().map(|a| a.as_array());
    let states = py
        .detach(|| rs::viterbi(p_view, t_view, i_view))
        .into_pyresult()?;
    Ok(states.into_pyarray(py))
}

/// Discriminative Viterbi decoding given log-posteriors and log-transitions.
///
/// Releases the GIL while running. Do not modify input arrays from another
/// thread until the call returns.
#[pyfunction]
#[pyo3(name = "viterbi_discriminative", signature = (log_prob, log_trans, *, log_init=None))]
pub fn py_viterbi_discriminative<'py>(
    py: Python<'py>,
    log_prob: ArrayIn2<'py, f32>,
    log_trans: ArrayIn2<'py, f32>,
    log_init: Option<ArrayIn1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let p_view = log_prob.as_array();
    let t_view = log_trans.as_array();
    let i_view = log_init.as_ref().map(|a| a.as_array());
    let states = py
        .detach(|| rs::viterbi_discriminative(p_view, t_view, i_view))
        .into_pyresult()?;
    Ok(states.into_pyarray(py))
}

/// Binary-state Viterbi decoding (`log_prob` must have 2 rows).
///
/// Releases the GIL while running. Do not modify input arrays from another
/// thread until the call returns.
#[pyfunction]
#[pyo3(name = "viterbi_binary", signature = (log_prob, log_trans))]
pub fn py_viterbi_binary<'py>(
    py: Python<'py>,
    log_prob: ArrayIn2<'py, f32>,
    log_trans: ArrayIn2<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let p_view = log_prob.as_array();
    let t_view = log_trans.as_array();
    let states = py
        .detach(|| rs::viterbi_binary(p_view, t_view))
        .into_pyresult()?;
    Ok(states.into_pyarray(py))
}

/// Uniform HMM transition matrix of shape `(n_states, n_states)`.
#[pyfunction]
#[pyo3(name = "transition_uniform", signature = (n_states))]
pub fn py_transition_uniform<'py>(
    py: Python<'py>,
    n_states: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if n_states == 0 {
        return Err(PyValueError::new_err("n_states: must be > 0"));
    }
    Ok(rs::transition_uniform(n_states).into_pyarray(py))
}

/// Self-loop HMM transition matrix of shape `(n_states, n_states)`.
#[pyfunction]
#[pyo3(name = "transition_loop", signature = (n_states, prob))]
pub fn py_transition_loop<'py>(
    py: Python<'py>,
    n_states: usize,
    prob: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if n_states == 0 {
        return Err(PyValueError::new_err("n_states: must be > 0"));
    }
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(PyValueError::new_err(format!(
            "prob: must be in [0, 1], got {prob}"
        )));
    }
    Ok(rs::transition_loop(n_states, prob).into_pyarray(py))
}

/// Cyclic HMM transition matrix of shape `(n_states, n_states)`.
#[pyfunction]
#[pyo3(name = "transition_cycle", signature = (n_states, prob))]
pub fn py_transition_cycle<'py>(
    py: Python<'py>,
    n_states: usize,
    prob: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if n_states == 0 {
        return Err(PyValueError::new_err("n_states: must be > 0"));
    }
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(PyValueError::new_err(format!(
            "prob: must be in [0, 1], got {prob}"
        )));
    }
    Ok(rs::transition_cycle(n_states, prob).into_pyarray(py))
}

/// Local (banded) HMM transition matrix of shape `(n_states, n_states)`.
#[pyfunction]
#[pyo3(name = "transition_local", signature = (n_states, width))]
pub fn py_transition_local<'py>(
    py: Python<'py>,
    n_states: usize,
    width: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if n_states == 0 {
        return Err(PyValueError::new_err("n_states: must be > 0"));
    }
    if width == 0 {
        return Err(PyValueError::new_err("width: must be > 0"));
    }
    Ok(rs::transition_local(n_states, width).into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_dtw, m)?)?;
    m.add_function(wrap_pyfunction!(py_dtw_backtracking, m)?)?;
    m.add_function(wrap_pyfunction!(py_path_to_steps, m)?)?;
    m.add_function(wrap_pyfunction!(py_rqa, m)?)?;
    m.add_function(wrap_pyfunction!(py_viterbi, m)?)?;
    m.add_function(wrap_pyfunction!(py_viterbi_discriminative, m)?)?;
    m.add_function(wrap_pyfunction!(py_viterbi_binary, m)?)?;
    m.add_function(wrap_pyfunction!(py_transition_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(py_transition_loop, m)?)?;
    m.add_function(wrap_pyfunction!(py_transition_cycle, m)?)?;
    m.add_function(wrap_pyfunction!(py_transition_local, m)?)?;
    Ok(())
}
