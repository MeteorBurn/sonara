use crate::array::{ArrayIn1, ArrayIn2};
use crate::filters::parse_fmin_hz;
use numpy::{Complex32, IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::IntoPyResult;
use sonara::core::constantq;
use sonara::core::spectrum as rs;
use sonara::types::{PadMode, WindowSpec};

/// Owned interval specification parsed from a Python `intervals` argument.
pub(crate) enum OwnedVqtIntervals {
    Equal,
    Pythagorean,
    Ji3,
    Ji5,
    Ji7,
    Custom(Vec<f32>),
}

impl OwnedVqtIntervals {
    pub(crate) fn as_ref(&self) -> constantq::VqtIntervals<'_> {
        match self {
            Self::Equal => constantq::VqtIntervals::Equal,
            Self::Pythagorean => constantq::VqtIntervals::Pythagorean,
            Self::Ji3 => constantq::VqtIntervals::Ji3,
            Self::Ji5 => constantq::VqtIntervals::Ji5,
            Self::Ji7 => constantq::VqtIntervals::Ji7,
            Self::Custom(v) => constantq::VqtIntervals::Custom(v.as_slice()),
        }
    }

    pub(crate) fn default_bins_per_octave(&self) -> usize {
        match self {
            Self::Custom(v) => v.len(),
            _ => 12,
        }
    }
}

/// Parse a Python `intervals` argument: `"equal"`, `"pythagorean"`, `"ji3"`, `"ji5"`, `"ji7"`,
/// or a sequence of ascending float ratios in `[1, 2)`.
pub(crate) fn parse_vqt_intervals(obj: &Bound<'_, PyAny>) -> PyResult<OwnedVqtIntervals> {
    if let Ok(name) = obj.extract::<String>() {
        return match name.trim().to_ascii_lowercase().as_str() {
            "equal" => Ok(OwnedVqtIntervals::Equal),
            "pythagorean" => Ok(OwnedVqtIntervals::Pythagorean),
            "ji3" => Ok(OwnedVqtIntervals::Ji3),
            "ji5" => Ok(OwnedVqtIntervals::Ji5),
            "ji7" => Ok(OwnedVqtIntervals::Ji7),
            _ => Err(PyValueError::new_err(format!(
                "unknown intervals {name:?}; expected 'equal', 'pythagorean', 'ji3', 'ji5', 'ji7', or a sequence of ratios in [1, 2)"
            ))),
        };
    }
    if let Ok(ratios) = obj.extract::<Vec<f32>>() {
        if ratios.is_empty() {
            return Err(PyValueError::new_err(
                "intervals: custom interval ratios must not be empty",
            ));
        }
        return Ok(OwnedVqtIntervals::Custom(ratios));
    }
    Err(PyValueError::new_err(
        "intervals must be a system name ('equal', 'pythagorean', 'ji3', 'ji5', 'ji7') or a sequence of floats in [1, 2)",
    ))
}

/// Short-time Fourier Transform.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "stft", signature = (y, *, n_fft=2048, hop_length=None, win_length=None, window="hann", center=true, pad_mode="constant"))]
pub fn py_stft<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    n_fft: usize,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: &str,
    center: bool,
    pad_mode: &str,
) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
    let win = WindowSpec::Named(window.to_string());
    let pm = PadMode::from_str(pad_mode).into_pyresult()?;
    let y_view = y.as_array();
    let result = py
        .detach(|| rs::stft(y_view, n_fft, hop_length, win_length, &win, center, pm))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Inverse Short-time Fourier Transform.
///
/// Releases the GIL while running. Do not modify `stft_matrix` from another
/// thread until the call returns.
#[pyfunction]
#[pyo3(name = "istft", signature = (stft_matrix, *, hop_length=None, win_length=None, window="hann", center=true, length=None))]
pub fn py_istft<'py>(
    py: Python<'py>,
    stft_matrix: ArrayIn2<'py, Complex32>,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: &str,
    center: bool,
    length: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let win = WindowSpec::Named(window.to_string());
    let stft_view = stft_matrix.as_array();
    let result = py
        .detach(|| rs::istft(stft_view, hop_length, win_length, &win, center, length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "power_to_db", signature = (s, *, ref_power=1.0, amin=1e-10, top_db=80.0))]
pub fn py_power_to_db<'py>(
    py: Python<'py>,
    s: ArrayIn2<'py, f32>,
    ref_power: f32,
    amin: f32,
    top_db: f32,
) -> Bound<'py, PyArray2<f32>> {
    let top = if top_db > 0.0 { Some(top_db) } else { None };
    rs::power_to_db(s.as_array(), ref_power, amin, top).into_pyarray(py)
}

#[pyfunction]
#[pyo3(name = "amplitude_to_db", signature = (s, *, ref_amplitude=1.0, amin=1e-5, top_db=80.0))]
pub fn py_amplitude_to_db<'py>(
    py: Python<'py>,
    s: ArrayIn2<'py, f32>,
    ref_amplitude: f32,
    amin: f32,
    top_db: f32,
) -> Bound<'py, PyArray2<f32>> {
    let top = if top_db > 0.0 { Some(top_db) } else { None };
    rs::amplitude_to_db(s.as_array(), ref_amplitude, amin, top).into_pyarray(py)
}

/// Griffin-Lim phase reconstruction from a magnitude spectrogram.
///
/// Releases the GIL while running. Do not modify `s_mag` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "griffinlim", signature = (s_mag, *, n_iter=32, hop_length=None, win_length=None, window="hann"))]
pub fn py_griffinlim<'py>(
    py: Python<'py>,
    s_mag: ArrayIn2<'py, f32>,
    n_iter: usize,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: &str,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let win = WindowSpec::Named(window.to_string());
    let s_view = s_mag.as_array();
    let result = py
        .detach(|| rs::griffinlim(s_view, n_iter, hop_length, win_length, &win))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "db_to_power", signature = (s_db, *, ref_power=1.0))]
pub fn py_db_to_power<'py>(
    py: Python<'py>,
    s_db: ArrayIn2<'py, f32>,
    ref_power: f32,
) -> Bound<'py, PyArray2<f32>> {
    rs::db_to_power(s_db.as_array(), ref_power).into_pyarray(py)
}

#[pyfunction]
#[pyo3(name = "db_to_amplitude", signature = (s_db, *, ref_amplitude=1.0))]
pub fn py_db_to_amplitude<'py>(
    py: Python<'py>,
    s_db: ArrayIn2<'py, f32>,
    ref_amplitude: f32,
) -> Bound<'py, PyArray2<f32>> {
    rs::db_to_amplitude(s_db.as_array(), ref_amplitude).into_pyarray(py)
}

#[pyfunction]
#[pyo3(name = "magphase", signature = (d, *, power=1.0))]
pub fn py_magphase<'py>(
    py: Python<'py>,
    d: ArrayIn2<'py, Complex32>,
    power: f32,
) -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<Complex32>>) {
    let (mag, phase) = rs::magphase(d.as_array(), power);
    (mag.into_pyarray(py), phase.into_pyarray(py))
}

/// Phase vocoder time-stretching of an STFT matrix.
///
/// Releases the GIL while running. Do not modify `d` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "phase_vocoder", signature = (d, *, rate, hop_length=None))]
pub fn py_phase_vocoder<'py>(
    py: Python<'py>,
    d: ArrayIn2<'py, Complex32>,
    rate: f32,
    hop_length: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
    let d_view = d.as_array();
    let result = py
        .detach(|| rs::phase_vocoder(d_view, rate, hop_length))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Per-Channel Energy Normalization (PCEN).
///
/// Releases the GIL while running. Do not modify `s` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "pcen", signature = (s, *, sr=22050.0, hop_length=512, gain=0.98, bias=2.0, power=0.5, time_constant=0.4, eps=1e-6))]
pub fn py_pcen<'py>(
    py: Python<'py>,
    s: ArrayIn2<'py, f32>,
    sr: f32,
    hop_length: usize,
    gain: f32,
    bias: f32,
    power: f32,
    time_constant: f32,
    eps: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let s_view = s.as_array();
    let result = py
        .detach(|| rs::pcen(s_view, sr, hop_length, gain, bias, power, time_constant, eps))
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "perceptual_weighting", signature = (s, frequencies, *, kind="A"))]
pub fn py_perceptual_weighting<'py>(
    py: Python<'py>,
    s: ArrayIn2<'py, f32>,
    frequencies: ArrayIn1<'py, f32>,
    kind: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    rs::perceptual_weighting(s.as_array(), frequencies.as_array(), kind)
        .map(|r| r.into_pyarray(py))
        .into_pyresult()
}

// CQT functions
/// Constant-Q Transform.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "cqt", signature = (y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, filter_scale=1.0, tuning=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn py_cqt<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: f32,
    tuning: f32,
) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
    let y_view = y.as_array();
    let result = py
        .detach(|| {
            constantq::vqt_with_intervals(
                y_view,
                sr,
                hop_length,
                fmin,
                n_bins,
                bins_per_octave,
                filter_scale,
                0.0,
                tuning,
                constantq::VqtIntervals::Equal,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Variable-Q Transform.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "vqt", signature = (y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=None, filter_scale=1.0, gamma=0.0, tuning=0.0, intervals=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_vqt<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    n_bins: usize,
    bins_per_octave: Option<usize>,
    filter_scale: f32,
    gamma: f32,
    tuning: f32,
    intervals: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
    let parsed_intervals = match intervals {
        Some(obj) => parse_vqt_intervals(obj)?,
        None => OwnedVqtIntervals::Equal,
    };
    let bpo = bins_per_octave.unwrap_or_else(|| parsed_intervals.default_bins_per_octave());
    let y_view = y.as_array();
    let result = py
        .detach(|| {
            constantq::vqt_with_intervals(
                y_view,
                sr,
                hop_length,
                fmin,
                n_bins,
                bpo,
                filter_scale,
                gamma,
                tuning,
                parsed_intervals.as_ref(),
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Hybrid Constant-Q Transform.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "hybrid_cqt", signature = (y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, filter_scale=1.0))]
pub fn py_hybrid_cqt<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: f32,
) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
    let y_view = y.as_array();
    let result = py
        .detach(|| {
            sonara::core::constantq::hybrid_cqt(
                y_view,
                sr,
                hop_length,
                fmin,
                n_bins,
                bins_per_octave,
                filter_scale,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Pseudo Constant-Q Transform magnitude.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "pseudo_cqt", signature = (y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, filter_scale=1.0))]
pub fn py_pseudo_cqt<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let y_view = y.as_array();
    let result = py
        .detach(|| {
            sonara::core::constantq::pseudo_cqt(
                y_view,
                sr,
                hop_length,
                fmin,
                n_bins,
                bins_per_octave,
                filter_scale,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Inverse Constant-Q Transform.
///
/// Releases the GIL while running. Do not modify `cq` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "icqt", signature = (cq, *, sr=22050, hop_length=512, fmin=None, bins_per_octave=12, filter_scale=1.0))]
pub fn py_icqt<'py>(
    py: Python<'py>,
    cq: ArrayIn2<'py, Complex32>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    bins_per_octave: usize,
    filter_scale: f32,
) -> PyResult<Bound<'py, numpy::PyArray1<f32>>> {
    let cq_view = cq.as_array();
    let result = py
        .detach(|| {
            sonara::core::constantq::icqt(
                cq_view,
                sr,
                hop_length,
                fmin,
                bins_per_octave,
                filter_scale,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Griffin-Lim phase reconstruction from a CQT magnitude spectrogram.
///
/// Releases the GIL while running. Do not modify `cq_mag` from another thread
/// until the call returns.
#[pyfunction]
#[pyo3(name = "griffinlim_cqt", signature = (cq_mag, *, sr=22050, hop_length=512, fmin=None, bins_per_octave=12, n_iter=32))]
pub fn py_griffinlim_cqt<'py>(
    py: Python<'py>,
    cq_mag: ArrayIn2<'py, f32>,
    sr: u32,
    hop_length: usize,
    fmin: Option<f32>,
    bins_per_octave: usize,
    n_iter: usize,
) -> PyResult<Bound<'py, numpy::PyArray1<f32>>> {
    let cq_view = cq_mag.as_array();
    let result = py
        .detach(|| {
            sonara::core::constantq::griffinlim_cqt(
                cq_view,
                sr,
                hop_length,
                fmin,
                bins_per_octave,
                n_iter,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

// Pitch functions
/// Fundamental frequency estimation using the YIN algorithm.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "yin", signature = (y, *, fmin, fmax, sr=22050, frame_length=2048, hop_length=None, trough_threshold=0.1))]
pub fn py_yin<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    fmin: f32,
    fmax: f32,
    sr: u32,
    frame_length: usize,
    hop_length: Option<usize>,
    trough_threshold: f32,
) -> PyResult<Bound<'py, numpy::PyArray1<f32>>> {
    let y_view = y.as_array();
    let result = py
        .detach(|| {
            sonara::core::pitch::yin(
                y_view,
                fmin,
                fmax,
                sr,
                frame_length,
                hop_length,
                trough_threshold,
            )
        })
        .into_pyresult()?;
    Ok(result.into_pyarray(py))
}

/// Probabilistic YIN (pYIN) fundamental frequency estimation.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "pyin", signature = (y, *, fmin, fmax, sr=22050, frame_length=2048, hop_length=None))]
pub fn py_pyin<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    fmin: f32,
    fmax: f32,
    sr: u32,
    frame_length: usize,
    hop_length: Option<usize>,
) -> PyResult<(
    Bound<'py, numpy::PyArray1<f32>>,
    Bound<'py, numpy::PyArray1<bool>>,
    Bound<'py, numpy::PyArray1<f32>>,
)> {
    let y_view = y.as_array();
    let (f0, voiced, prob) = py
        .detach(|| sonara::core::pitch::pyin(y_view, fmin, fmax, sr, frame_length, hop_length))
        .into_pyresult()?;
    Ok((
        f0.into_pyarray(py),
        voiced.into_pyarray(py),
        prob.into_pyarray(py),
    ))
}

/// Estimate tuning offset (in fractions of a bin) from a signal.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "estimate_tuning", signature = (*, y=None, sr=22050, n_fft=None, resolution=None, bins_per_octave=None))]
pub fn py_estimate_tuning(
    py: Python<'_>,
    y: Option<ArrayIn1<'_, f32>>,
    sr: u32,
    n_fft: Option<usize>,
    resolution: Option<f32>,
    bins_per_octave: Option<usize>,
) -> PyResult<f32> {
    let y_view = y.as_ref().map(|a| a.as_array());
    py.detach(|| {
        sonara::core::pitch::estimate_tuning(y_view, sr, n_fft, resolution, bins_per_octave)
    })
    .into_pyresult()
}

#[pyfunction]
#[pyo3(name = "pitch_tuning", signature = (pitches, *, resolution=None, bins_per_octave=None))]
pub fn py_pitch_tuning(
    pitches: Vec<f32>,
    resolution: Option<f32>,
    bins_per_octave: Option<usize>,
) -> PyResult<f32> {
    sonara::core::pitch::pitch_tuning(&pitches, resolution, bins_per_octave).into_pyresult()
}

/// Pitch tracking on thresholded parabolically interpolated STFT.
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "piptrack", signature = (y, *, sr=22050, n_fft=2048, hop_length=None))]
pub fn py_piptrack<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    n_fft: usize,
    hop_length: Option<usize>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let y_view = y.as_array();
    let (p, m) = py
        .detach(|| sonara::core::pitch::piptrack(y_view, sr, n_fft, hop_length))
        .into_pyresult()?;
    Ok((p.into_pyarray(py), m.into_pyarray(py)))
}

// Harmonic functions
#[pyfunction]
#[pyo3(name = "salience", signature = (s, freqs, *, harmonics, weights=None, fill_value=0.0))]
pub fn py_salience<'py>(
    py: Python<'py>,
    s: ArrayIn2<'py, f32>,
    freqs: ArrayIn1<'py, f32>,
    harmonics: Vec<usize>,
    weights: Option<Vec<f32>>,
    fill_value: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    sonara::core::harmonic::salience(
        s.as_array(),
        freqs.as_array(),
        &harmonics,
        weights.as_deref(),
        fill_value,
    )
    .map(|r| r.into_pyarray(py))
    .into_pyresult()
}

#[pyfunction]
#[pyo3(name = "interp_harmonics", signature = (s, freqs, *, harmonics, fill_value=0.0))]
pub fn py_interp_harmonics<'py>(
    py: Python<'py>,
    s: ArrayIn2<'py, f32>,
    freqs: ArrayIn1<'py, f32>,
    harmonics: Vec<f32>,
    fill_value: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    sonara::core::harmonic::interp_harmonics(s.as_array(), freqs.as_array(), &harmonics, fill_value)
        .map(|r| r.into_pyarray(py))
        .into_pyresult()
}

#[pyfunction]
#[pyo3(name = "f0_harmonics", signature = (s, freqs, f0, *, harmonics, fill_value=0.0))]
pub fn py_f0_harmonics<'py>(
    py: Python<'py>,
    s: ArrayIn2<'py, f32>,
    freqs: ArrayIn1<'py, f32>,
    f0: ArrayIn1<'py, f32>,
    harmonics: Vec<f32>,
    fill_value: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    sonara::core::harmonic::f0_harmonics(
        s.as_array(),
        freqs.as_array(),
        f0.as_array(),
        &harmonics,
        fill_value,
    )
    .map(|r| r.into_pyarray(py))
    .into_pyresult()
}

/// Multi-rate elliptic SOS IIR pitch transform (`librosa.iirt(..., flayout="sos")`).
///
/// Releases the GIL while running. Do not modify `y` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "iirt", signature = (y, *, sr=22050, win_length=2048, hop_length=None, center=true, tuning=0.0, fmin=None, n_filters=85))]
#[allow(clippy::too_many_arguments)]
pub fn py_iirt<'py>(
    py: Python<'py>,
    y: ArrayIn1<'py, f32>,
    sr: u32,
    win_length: usize,
    hop_length: Option<usize>,
    center: bool,
    tuning: f32,
    fmin: Option<&Bound<'py, PyAny>>,
    n_filters: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let hop = hop_length.unwrap_or(win_length / 4);
    let y_view = y.as_array();
    let out = py
        .detach(|| rs::iirt(y_view, sr, win_length, hop, center, tuning, fmin_hz, n_filters))
        .into_pyresult()?;
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_stft, m)?)?;
    m.add_function(wrap_pyfunction!(py_istft, m)?)?;
    m.add_function(wrap_pyfunction!(py_iirt, m)?)?;
    m.add_function(wrap_pyfunction!(py_power_to_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_amplitude_to_db, m)?)?;
    m.add_function(wrap_pyfunction!(py_db_to_power, m)?)?;
    m.add_function(wrap_pyfunction!(py_db_to_amplitude, m)?)?;
    m.add_function(wrap_pyfunction!(py_magphase, m)?)?;
    m.add_function(wrap_pyfunction!(py_phase_vocoder, m)?)?;
    m.add_function(wrap_pyfunction!(py_pcen, m)?)?;
    m.add_function(wrap_pyfunction!(py_perceptual_weighting, m)?)?;
    m.add_function(wrap_pyfunction!(py_griffinlim, m)?)?;
    // CQT
    m.add_function(wrap_pyfunction!(py_cqt, m)?)?;
    m.add_function(wrap_pyfunction!(py_vqt, m)?)?;
    m.add_function(wrap_pyfunction!(py_hybrid_cqt, m)?)?;
    m.add_function(wrap_pyfunction!(py_pseudo_cqt, m)?)?;
    m.add_function(wrap_pyfunction!(py_icqt, m)?)?;
    m.add_function(wrap_pyfunction!(py_griffinlim_cqt, m)?)?;
    // Pitch
    m.add_function(wrap_pyfunction!(py_yin, m)?)?;
    m.add_function(wrap_pyfunction!(py_pyin, m)?)?;
    m.add_function(wrap_pyfunction!(py_estimate_tuning, m)?)?;
    m.add_function(wrap_pyfunction!(py_pitch_tuning, m)?)?;
    m.add_function(wrap_pyfunction!(py_piptrack, m)?)?;
    // Harmonic
    m.add_function(wrap_pyfunction!(py_salience, m)?)?;
    m.add_function(wrap_pyfunction!(py_interp_harmonics, m)?)?;
    m.add_function(wrap_pyfunction!(py_f0_harmonics, m)?)?;
    Ok(())
}
