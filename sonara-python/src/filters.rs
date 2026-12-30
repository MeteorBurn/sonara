use crate::array::{ArrayIn1, ArrayIn2};
use crate::core::spectrum::parse_vqt_intervals;
use crate::feature::spectral::{parse_fb_norm_input, NormInput};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::IntoPyResult;
use sonara::core::convert;
use sonara::filters as rs;
use sonara::types::WindowSpec;

/// Parse a Python `norm` argument for filterbanks (`None`, `"slaney"`, `"none"`, or positive/inf float).
pub(crate) fn parse_filterbank_norm(
    norm: Option<&Bound<'_, PyAny>>,
) -> PyResult<rs::FilterBankNorm> {
    let Some(obj) = norm else {
        return Ok(rs::FilterBankNorm::None);
    };
    if obj.is_none() {
        return Ok(rs::FilterBankNorm::None);
    }
    if obj.extract::<bool>().is_ok() {
        return Err(PyValueError::new_err(
            "norm must be None, 'slaney', or a positive float / inf, not bool",
        ));
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(rs::FilterBankNorm::None),
            "slaney" => Ok(rs::FilterBankNorm::Slaney),
            "1" | "l1" => Ok(rs::FilterBankNorm::Lp(1.0)),
            "2" | "l2" => Ok(rs::FilterBankNorm::Lp(2.0)),
            "inf" | "linf" | "l_inf" | "max" => Ok(rs::FilterBankNorm::Lp(f64::INFINITY)),
            _ => Err(PyValueError::new_err(format!(
                "invalid norm {s:?}; expected None, 'slaney', or a positive number / inf"
            ))),
        };
    }
    if let Ok(p) = obj.extract::<f64>() {
        return Ok(rs::FilterBankNorm::Lp(p));
    }
    Err(PyValueError::new_err(
        "norm must be None, 'slaney', or a positive float / inf",
    ))
}

/// Parse an optional `fmin` argument as Hz (`float`) or note name (`"C1"`).
pub(crate) fn parse_fmin_hz(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<f32>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if obj.extract::<bool>().is_ok() {
        return Err(PyValueError::new_err("fmin must be a float or note name"));
    }
    if let Ok(s) = obj.extract::<String>() {
        let hz = convert::note_to_hz(&s, None).into_pyresult()?;
        return Ok(Some(hz));
    }
    if let Ok(hz) = obj.extract::<f32>() {
        return Ok(Some(hz));
    }
    Err(PyValueError::new_err(
        "fmin must be a positive float (Hz) or SPN note name (e.g. 'C1')",
    ))
}

/// Parse an optional `bandwidths` argument as scalar float or 1-D sequence of floats.
fn parse_bandwidths(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f32>>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if obj.extract::<bool>().is_ok() {
        return Err(PyValueError::new_err(
            "bandwidths must be a positive float or 1-D sequence of floats",
        ));
    }
    if let Ok(scalar) = obj.extract::<f32>() {
        return Ok(Some(vec![scalar]));
    }
    if let Ok(arr) = obj.extract::<ArrayIn1<'_, f32>>() {
        return Ok(Some(arr.as_array().to_vec()));
    }
    Err(PyValueError::new_err(
        "bandwidths must be a positive float or 1-D sequence of floats",
    ))
}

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

/// Build a general frequency filter bank mapping `freq_in` onto `freq_out` band centers.
#[pyfunction]
#[pyo3(name = "frequency_filterbank", signature = (freq_in, freq_out, *, bandwidths=None, window="triangle", scale="linear", norm=None))]
pub fn py_frequency_filterbank<'py>(
    py: Python<'py>,
    freq_in: ArrayIn1<'py, f32>,
    freq_out: ArrayIn1<'py, f32>,
    bandwidths: Option<&Bound<'py, PyAny>>,
    window: Option<&str>,
    scale: &str,
    norm: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let bw = parse_bandwidths(bandwidths)?;
    let win = match window {
        None => rs::FilterBankWindow::Boxcar,
        Some(s) => rs::FilterBankWindow::parse(s).into_pyresult()?,
    };
    let sc = rs::FilterScale::parse(scale).into_pyresult()?;
    let nrm = parse_filterbank_norm(norm)?;
    let fi_vec = freq_in.as_array().to_vec();
    let fo_vec = freq_out.as_array().to_vec();
    let fb = py
        .detach(|| rs::frequency_filterbank(&fi_vec, &fo_vec, bw.as_deref(), win, sc, nrm))
        .into_pyresult()?;
    Ok(fb.into_pyarray(py))
}

/// Create a logarithmic-frequency filter bank (`librosa.filters.logfrequency`).
#[pyfunction]
#[pyo3(name = "logfrequency", signature = (*, sr=22050.0, n_fft=2048, n_bins=None, bins_per_octave=12, fmin=None, tuning=0.0, window="triangle", norm=Some(NormInput::Str("slaney".to_string()))))]
#[allow(clippy::too_many_arguments)]
pub fn py_logfrequency<'py>(
    py: Python<'py>,
    sr: f32,
    n_fft: usize,
    n_bins: Option<usize>,
    bins_per_octave: usize,
    fmin: Option<&Bound<'py, PyAny>>,
    tuning: f32,
    window: Option<&str>,
    norm: Option<NormInput>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let win = match window {
        None => rs::FilterBankWindow::Boxcar,
        Some(s) => rs::FilterBankWindow::parse(s).into_pyresult()?,
    };
    let nrm = parse_fb_norm_input(norm)?;
    let fb = py
        .detach(|| rs::logfrequency(sr, n_fft, n_bins, bins_per_octave, fmin_hz, tuning, win, nrm))
        .into_pyresult()?;
    Ok(fb.into_pyarray(py))
}

/// Create a musical pitch-anchored filter bank (`librosa.filters.pitch_filterbank`).
#[pyfunction]
#[pyo3(name = "pitch_filterbank", signature = (*, sr=22050.0, n_fft=2048, n_pitches=128, fmin=None, intervals=None, bins_per_octave=None, tuning=0.0, window=None, norm=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_pitch_filterbank<'py>(
    py: Python<'py>,
    sr: f32,
    n_fft: usize,
    n_pitches: usize,
    fmin: Option<&Bound<'py, PyAny>>,
    intervals: Option<&Bound<'py, PyAny>>,
    bins_per_octave: Option<usize>,
    tuning: f32,
    window: Option<&str>,
    norm: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let parsed_intervals = match intervals {
        Some(obj) if !obj.is_none() => parse_vqt_intervals(obj)?,
        _ => crate::core::spectrum::OwnedVqtIntervals::Equal,
    };
    let bpo = bins_per_octave.unwrap_or_else(|| parsed_intervals.default_bins_per_octave());
    let win = match window {
        None => rs::FilterBankWindow::Boxcar,
        Some(s) => rs::FilterBankWindow::parse(s).into_pyresult()?,
    };
    let nrm = parse_filterbank_norm(norm)?;
    let fb = py
        .detach(|| {
            rs::pitch_filterbank(
                sr,
                n_fft,
                n_pitches,
                fmin_hz,
                parsed_intervals.as_ref(),
                bpo,
                tuning,
                win,
                nrm,
            )
        })
        .into_pyresult()?;
    Ok(fb.into_pyarray(py))
}

/// Build a pitch-informed NMF template basis `(1 + n_fft/2, n_pitches + n_residual)`.
///
/// Releases the GIL while running. Do not modify `residual` from another thread until
/// the call returns.
#[pyfunction]
#[pyo3(name = "pitch_basis", signature = (*, sr=22050.0, n_fft=2048, n_pitches=84, fmin=None, bins_per_octave=12, tuning=0.0, harmonics=None, harmonic_weights=None, window="triangle", n_residual=5, residual=None, offset=1e-4, norm=Some(NormInput::Float(2.0))))]
#[allow(clippy::too_many_arguments)]
pub fn py_pitch_basis<'py>(
    py: Python<'py>,
    sr: f32,
    n_fft: usize,
    n_pitches: usize,
    fmin: Option<&Bound<'py, PyAny>>,
    bins_per_octave: usize,
    tuning: f32,
    harmonics: Option<ArrayIn1<'py, f32>>,
    harmonic_weights: Option<ArrayIn1<'py, f32>>,
    window: Option<&str>,
    n_residual: usize,
    residual: Option<ArrayIn2<'py, f32>>,
    offset: f32,
    norm: Option<NormInput>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let win = match window {
        None => rs::FilterBankWindow::Boxcar,
        Some(s) => rs::FilterBankWindow::parse(s).into_pyresult()?,
    };
    let norm_p: Option<f64> = match norm {
        None => None,
        Some(NormInput::Bool(_)) => {
            return Err(PyValueError::new_err(
                "norm must be None or a positive float / inf, not bool",
            ));
        }
        Some(NormInput::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "none" => None,
            "1" | "l1" => Some(1.0),
            "2" | "l2" => Some(2.0),
            "inf" | "linf" | "l_inf" | "max" => Some(f64::INFINITY),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "invalid norm {s:?}; expected None or a positive number / inf"
                )));
            }
        },
        Some(NormInput::Float(p)) => Some(p),
    };
    let h_vec = harmonics.map(|a| a.as_array().to_vec());
    let hw_vec = harmonic_weights.map(|a| a.as_array().to_vec());
    let res_view = residual.as_ref().map(|a| a.as_array());
    let basis = py
        .detach(|| {
            rs::pitch_basis(
                sr,
                n_fft,
                n_pitches,
                fmin_hz,
                bins_per_octave,
                tuning,
                h_vec.as_deref(),
                hw_vec.as_deref(),
                win,
                n_residual,
                res_view,
                offset,
                norm_p,
            )
        })
        .into_pyresult()?;
    Ok(basis.into_pyarray(py))
}

type PySosFilterBank<'py> = (Vec<Bound<'py, PyArray2<f64>>>, Bound<'py, PyArray1<u32>>);

/// Design a multi-rate elliptic SOS semitone filter bank (`(list[NDArray[float64]], NDArray[uint32])`).
#[pyfunction]
#[pyo3(name = "semitone_filterbank", signature = (*, fmin=None, n_bands=85, tuning=0.0))]
pub fn py_semitone_filterbank<'py>(
    py: Python<'py>,
    fmin: Option<&Bound<'py, PyAny>>,
    n_bands: usize,
    tuning: f32,
) -> PyResult<PySosFilterBank<'py>> {
    let fmin_hz = parse_fmin_hz(fmin)?;
    let (bank, rates) = py
        .detach(|| rs::semitone_filterbank(fmin_hz, n_bands, tuning))
        .into_pyresult()?;
    let py_bank: Vec<Bound<'py, PyArray2<f64>>> = bank
        .into_iter()
        .map(|secs| {
            let n_sec = secs.len();
            let flat: Vec<f64> = secs.into_iter().flatten().collect();
            numpy::ndarray::Array2::from_shape_vec((n_sec, 6), flat)
                .expect("n_sec * 6 matches flattened SOS")
                .into_pyarray(py)
        })
        .collect();
    let py_rates = PyArray1::from_vec(py, rates);
    Ok((py_bank, py_rates))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_mel, m)?)?;
    m.add_function(wrap_pyfunction!(py_pitch_to_chroma, m)?)?;
    m.add_function(wrap_pyfunction!(py_checkerboard_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(py_diagonal_filter, m)?)?;
    m.add_function(wrap_pyfunction!(py_frequency_filterbank, m)?)?;
    m.add_function(wrap_pyfunction!(py_logfrequency, m)?)?;
    m.add_function(wrap_pyfunction!(py_pitch_filterbank, m)?)?;
    m.add_function(wrap_pyfunction!(py_pitch_basis, m)?)?;
    m.add_function(wrap_pyfunction!(py_semitone_filterbank, m)?)?;
    Ok(())
}
