use crate::array::{ArrayIn1, ArrayIn2};
use numpy::ndarray::{ArrayView1, ArrayView2};
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sonara::tonal as rs;
use sonara::types::Float;

/// The core reads one frequency per row and takes roots of the power, so both are checked here.
fn check_power(power_spec: ArrayView2<Float>, freqs: ArrayView1<Float>) -> PyResult<()> {
    if freqs.len() != power_spec.nrows() {
        return Err(PyValueError::new_err(format!(
            "freqs has {} values, power_spec has {} rows; one frequency per row is needed",
            freqs.len(),
            power_spec.nrows()
        )));
    }
    if power_spec.iter().any(|&p| !(p >= 0.0 && p.is_finite())) {
        return Err(PyValueError::new_err(
            "power_spec must hold power, finite and not negative; decibels are not power",
        ));
    }
    Ok(())
}

/// A chord is read from twelve pitch classes.
fn check_pitch_classes(hpcp: ArrayView2<Float>) -> PyResult<()> {
    if hpcp.nrows() != 12 {
        return Err(PyValueError::new_err(format!(
            "hpcp must have 12 rows, one per pitch class, got {}",
            hpcp.nrows()
        )));
    }
    Ok(())
}

/// Harmonic Pitch Class Profile from a power spectrogram.
///
/// Releases the GIL while running. Do not modify `power_spec` or `freqs` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "hpcp", signature = (power_spec, freqs, *, n_harmonics=4, min_freq=40.0, max_freq=5000.0, peak_threshold=0.0, max_peaks=50))]
pub fn py_hpcp<'py>(
    py: Python<'py>,
    power_spec: ArrayIn2<'py, Float>,
    freqs: ArrayIn1<'py, Float>,
    n_harmonics: usize,
    min_freq: Float,
    max_freq: Float,
    peak_threshold: Float,
    max_peaks: usize,
) -> PyResult<Bound<'py, PyArray2<Float>>> {
    let power_view = power_spec.as_array();
    let freqs_view = freqs.as_array();
    check_power(power_view, freqs_view)?;
    let result = py.detach(|| {
        rs::hpcp(
            power_view,
            freqs_view,
            n_harmonics,
            min_freq,
            max_freq,
            peak_threshold,
            max_peaks,
        )
    });
    Ok(PyArray2::from_owned_array(py, result))
}

#[pyfunction]
#[pyo3(name = "chords_from_beats")]
pub fn py_chords_from_beats<'py>(
    _py: Python<'py>,
    hpcp: ArrayIn2<'py, Float>,
    beats: Vec<usize>,
) -> PyResult<Vec<String>> {
    check_pitch_classes(hpcp.as_array())?;
    Ok(rs::chords_from_beats(hpcp.as_array(), &beats))
}

#[pyfunction]
#[pyo3(name = "chords_from_frames", signature = (hpcp, *, segment_frames=10))]
pub fn py_chords_from_frames<'py>(
    _py: Python<'py>,
    hpcp: ArrayIn2<'py, Float>,
    segment_frames: usize,
) -> PyResult<Vec<String>> {
    check_pitch_classes(hpcp.as_array())?;
    Ok(rs::chords_from_frames(hpcp.as_array(), segment_frames))
}

#[pyfunction]
#[pyo3(name = "chord_descriptors")]
pub fn py_chord_descriptors<'py>(
    py: Python<'py>,
    chords: Vec<String>,
    duration_sec: Float,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let desc = rs::chord_descriptors(&chords, duration_sec);
    let d = pyo3::types::PyDict::new(py);
    d.set_item("predominant_chord", desc.predominant_chord)?;
    d.set_item("chord_change_rate", desc.change_rate)?;
    d.set_item("n_unique", desc.n_unique)?;
    Ok(d)
}

/// Mean spectral dissonance across sounding frames of a power spectrogram.
///
/// Releases the GIL while running. Do not modify `power_spec` or `freqs` from
/// another thread until the call returns.
#[pyfunction]
#[pyo3(name = "dissonance", signature = (power_spec, freqs, *, peak_threshold=0.0, max_peaks=50))]
pub fn py_dissonance<'py>(
    py: Python<'py>,
    power_spec: ArrayIn2<'py, Float>,
    freqs: ArrayIn1<'py, Float>,
    peak_threshold: Float,
    max_peaks: usize,
) -> PyResult<Float> {
    let power_view = power_spec.as_array();
    let freqs_view = freqs.as_array();
    check_power(power_view, freqs_view)?;
    Ok(py.detach(|| rs::dissonance(power_view, freqs_view, peak_threshold, max_peaks)))
}

#[pyfunction]
#[pyo3(name = "dissonance_from_peaks")]
pub fn py_dissonance_from_peaks<'py>(
    _py: Python<'py>,
    peaks_freq: Vec<Float>,
    peaks_mag: Vec<Float>,
) -> PyResult<Float> {
    if peaks_freq.len() != peaks_mag.len() {
        return Err(PyValueError::new_err(
            "peaks_freq and peaks_mag must have the same length",
        ));
    }
    Ok(rs::dissonance_from_peaks(&peaks_freq, &peaks_mag))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_hpcp, m)?)?;
    m.add_function(wrap_pyfunction!(py_chords_from_beats, m)?)?;
    m.add_function(wrap_pyfunction!(py_chords_from_frames, m)?)?;
    m.add_function(wrap_pyfunction!(py_chord_descriptors, m)?)?;
    m.add_function(wrap_pyfunction!(py_dissonance, m)?)?;
    m.add_function(wrap_pyfunction!(py_dissonance_from_peaks, m)?)?;
    Ok(())
}
