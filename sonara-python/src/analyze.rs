use crate::array::AudioIn;
use numpy::ndarray::Axis;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use crate::error::{error_kind, IntoPyResult};
use crate::record_dict::{analysis_from_dict, result_to_dict};
use sonara::analyze as rs;

fn parse_config(
    mode: &str,
    features: Option<Vec<String>>,
    bpm_min: Option<f32>,
    bpm_max: Option<f32>,
    grid_mode: &str,
) -> PyResult<rs::AnalysisConfig> {
    let mode = rs::AnalysisMode::from_str(mode).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid mode '{}'. Valid modes: 'compact', 'playlist', 'full'",
            mode
        ))
    })?;
    // Rust owns canonical feature-name validation and case normalization so
    // every binding and direct core caller observes the same contract.
    let features = features.map(|f| f.into_iter().collect::<HashSet<_>>());
    let config = rs::AnalysisConfig {
        mode,
        features,
        bpm_min,
        bpm_max,
        grid_mode: grid_mode.parse::<rs::GridMode>().into_pyresult()?,
    };
    // A bad setting applies to every input: raise once here, before a batch
    // starts, instead of returning it as an error entry per file.
    config.validate().into_pyresult()?;
    Ok(config)
}

#[pyfunction]
#[pyo3(name = "analyze_file", signature = (path, *, sr=22050, mode="compact", features=None, bpm_min=None, bpm_max=None, grid_mode="sonara"))]
#[allow(clippy::too_many_arguments)]
pub fn py_analyze_file<'py>(
    py: Python<'py>,
    path: PathBuf,
    sr: u32,
    mode: &str,
    features: Option<Vec<String>>,
    bpm_min: Option<f32>,
    bpm_max: Option<f32>,
    grid_mode: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let config = parse_config(mode, features, bpm_min, bpm_max, grid_mode)?;
    // The analysis never touches Python: release the GIL while it runs.
    let result = py
        .detach(|| rs::analyze_file(&path, sr, &config))
        .into_pyresult()?;
    result_to_dict(py, &result)
}

#[pyfunction]
#[pyo3(name = "analyze_signal", signature = (y, *, sr=22050, target_sr=None, mode="compact", features=None, bpm_min=None, bpm_max=None, grid_mode="sonara"))]
#[allow(clippy::too_many_arguments)]
pub fn py_analyze_signal<'py>(
    py: Python<'py>,
    y: AudioIn<'py>,
    sr: u32,
    target_sr: Option<u32>,
    mode: &str,
    features: Option<Vec<String>>,
    bpm_min: Option<f32>,
    bpm_max: Option<f32>,
    grid_mode: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let config = parse_config(mode, features, bpm_min, bpm_max, grid_mode)?;
    let channels = match &y {
        AudioIn::Mono(y) => y.as_array().insert_axis(Axis(0)),
        AudioIn::Channels(y) => {
            // Other libraries hand out (samples, channels): read as channels,
            // that is thousands of channels of a few samples each. An empty
            // signal is left to the analyzer, which reports it as empty.
            let (n_channels, n_samples) = y.as_array().dim();
            if n_samples > 0 && n_channels > n_samples {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "y has shape ({n_channels}, {n_samples}), but a 2-D signal is \
                     (channels, samples); the array probably needs transposing: pass y.T"
                )));
            }
            y.as_array()
        }
    };
    let result = py
        .detach(|| rs::analyze_channels(channels, sr, target_sr.unwrap_or(0), &config))
        .into_pyresult()?;
    result_to_dict(py, &result)
}

/// Build a structured error entry for a file that failed to analyze.
///
/// Returns a dict with `path`, `error` (human-readable, includes container/
/// codec and underlying cause) and `error_kind` (short stable category).
fn error_to_dict<'py>(
    py: Python<'py>,
    path: &Path,
    err: &sonara::SonaraError,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    // `as_os_str` keeps the echoed path a `str` (a `Path` would become `pathlib.Path`).
    d.set_item("path", path.as_os_str())?;
    d.set_item("error", err.to_string())?;
    d.set_item("error_kind", error_kind(err))?;
    Ok(d)
}

/// Turn per-file analysis `Result`s into the input-ordered list of dicts.
///
/// Shared by both the plain and progress-callback code paths so the mapping
/// (success → feature dict + `"path"`; failure → error dict) lives in one place.
fn batch_results_to_dicts<'py>(
    py: Python<'py>,
    results: Vec<Result<rs::TrackAnalysis, sonara::SonaraError>>,
    paths: &[PathBuf],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    results
        .into_iter()
        .zip(paths.iter())
        .map(|(r, path)| match r {
            Ok(analysis) => {
                // Every batch entry carries its input path so consumers can
                // correlate results without zipping against the input list.
                let d = result_to_dict(py, &analysis)?;
                d.set_item("path", path.as_os_str())?;
                Ok(d)
            }
            Err(err) => error_to_dict(py, path, &err),
        })
        .collect()
}

/// Analyze many files in parallel, returning one entry per input path in order.
///
/// Unlike `analyze_file`, this never raises on a per-file decode/IO failure.
/// Every input path yields exactly one dict, in input order:
/// - success → the usual feature dict (unchanged);
/// - failure → `{ "path", "error", "error_kind" }`.
///
/// A single bad file therefore cannot abort analysis of a large library.
/// `ValueError` is raised only for whole-call configuration errors, which
/// apply to every path and are checked before any file is read: an invalid
/// `mode` or `grid_mode`, an unknown feature name, or an incomplete or invalid
/// `bpm_min` / `bpm_max` range.
///
/// `progress`, if given, must be callable and is invoked as `progress(done,
/// total)` in the calling thread after **each** file finishes (success or
/// failure), where `done` counts 1, 2, 3 up to `total == len(paths)` in
/// completion order (not input order). A raising/broken callback never aborts
/// the batch — its `Exception` is swallowed (per-file isolation). Any other
/// exception, such as `KeyboardInterrupt`, ends the calls and is raised in
/// place of the results once the remaining files are finished. `progress=None`
/// (the default) takes exactly the original code path with zero overhead.
#[pyfunction]
#[pyo3(name = "analyze_batch", signature = (paths, *, sr=22050, mode="compact", features=None, bpm_min=None, bpm_max=None, grid_mode="sonara", progress=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_analyze_batch<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    sr: u32,
    mode: &str,
    features: Option<Vec<String>>,
    bpm_min: Option<f32>,
    bpm_max: Option<f32>,
    grid_mode: &str,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let config = parse_config(mode, features, bpm_min, bpm_max, grid_mode)?;
    let path_refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();

    let results = match progress {
        // No callback: the batch never touches Python, so release the GIL for it
        // (other Python threads keep running while the files are analysed).
        None => py.detach(|| rs::analyze_batch(&path_refs, sr, &config)),
        Some(cb) => {
            // Fail fast on a non-callable so a typo can't silently no-op.
            if !cb.is_callable() {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "progress must be callable: progress(done: int, total: int) -> None",
                ));
            }
            let cb_py: Py<PyAny> = cb.unbind();
            let (results, interruption) = py.detach(|| {
                std::thread::scope(|scope| {
                    let (tx, rx) = mpsc::channel();
                    let (path_refs, config) = (&path_refs, &config);
                    // The workers only send: one that waited for the GIL would
                    // deadlock with a binding that holds it and waits for the pool.
                    let batch = scope.spawn(move || {
                        rs::analyze_batch_with(path_refs, sr, config, |_, _| {
                            // Fails only when nobody listens any more, after an interruption.
                            let _ = tx.send(());
                        })
                    });
                    let mut interruption = None;
                    // Counted here: the workers' own numbers can arrive out of order.
                    for (i, ()) in rx.into_iter().enumerate() {
                        interruption = Python::attach(|py| {
                            // Per-file isolation: an ordinary exception of the callback is
                            // dropped. Ctrl+C surfaces here too and must not be lost.
                            cb_py
                                .call1(py, (i + 1, paths.len()))
                                .err()
                                .filter(|e| !e.is_instance_of::<PyException>(py))
                        });
                        if interruption.is_some() {
                            break;
                        }
                    }
                    let results = batch
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    (results, interruption)
                })
            });
            if let Some(err) = interruption {
                return Err(err);
            }
            results
        }
    };

    batch_results_to_dicts(py, results, &paths)
}

// --- fingerprint ---
/// Pull a base64 fingerprint string out of a Python object that is either the
/// string itself or a mapping (TrackAnalysis/dict) carrying a `"fingerprint"` field.
fn extract_fp_string(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(s);
    }
    if let Ok(item) = obj.get_item("fingerprint") {
        if let Ok(s) = item.extract::<String>() {
            // A record that names its format must name this build's: fingerprints
            // of different versions are never compared (a bare string carries none).
            if let Some(version) = obj
                .get_item("fingerprint_version")
                .ok()
                .filter(|v| !v.is_none())
            {
                if !version.eq(sonara::fingerprint::FINGERPRINT_VERSION)? {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "fingerprint_version {} does not match this build's \
                         FINGERPRINT_VERSION {}; re-fingerprint the audio",
                        version.repr()?,
                        sonara::fingerprint::FINGERPRINT_VERSION
                    )));
                }
            }
            return Ok(s);
        }
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "fingerprint_match expects base64 fingerprint strings or analysis dicts \
         containing a 'fingerprint' field (request it with features=['fingerprint'])",
    ))
}

/// Similarity in [0, 1] between two acoustic fingerprints for duplicate detection.
///
/// Each argument may be a base64 `fingerprint` string or a `TrackAnalysis`/dict
/// that contains one. A score above ~0.30 indicates the same recording (see the
/// Rust `fingerprint` module docs for the BER→score mapping and threshold).
#[pyfunction]
#[pyo3(name = "fingerprint_match")]
pub fn py_fingerprint_match(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<f32> {
    let sa = extract_fp_string(a)?;
    let sb = extract_fp_string(b)?;
    let fa = sonara::fingerprint::decode_base64(&sa).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("invalid base64 fingerprint (first argument)")
    })?;
    let fb = sonara::fingerprint::decode_base64(&sb).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("invalid base64 fingerprint (second argument)")
    })?;
    Ok(sonara::fingerprint::match_score(&fa, &fb))
}

// ============================================================
// Augment lane: dict → TrackAnalysis ingestion + bindings
// ============================================================

/// Stable lowercase name for a [`rs::DependencyClass`] (part of the Python
/// API: the `class` value in `feature_dependencies()` rows).
fn class_name(class: rs::DependencyClass) -> &'static str {
    match class {
        rs::DependencyClass::Audio => "audio",
        rs::DependencyClass::FrameCurves => "frame_curves",
        rs::DependencyClass::Scalars => "scalars",
        rs::DependencyClass::Embedding => "embedding",
    }
}

/// Stable descriptive string for an [`rs::AugmentBlocker`] (the Python
/// `augment_blocker` return value; a structured form can come later).
fn blocker_to_string(blocker: &rs::AugmentBlocker) -> String {
    match blocker {
        rs::AugmentBlocker::UnknownFeature => "unknown feature".to_string(),
        rs::AugmentBlocker::NeedsAudio(class) => {
            format!("needs audio ({}-class feature)", class_name(*class))
        }
        rs::AugmentBlocker::SchemaVersionMismatch { record, current } => {
            format!("schema version mismatch (record {record}, current {current})")
        }
        rs::AugmentBlocker::EmbeddingVersionMismatch { record, current } => {
            format!("embedding version mismatch (record {record}, current {current})")
        }
        rs::AugmentBlocker::MissingEvidence(fields) => {
            format!("missing evidence: {}", fields.join(", "))
        }
    }
}

/// Is `key` missing in the dict? `None` counts as missing, as for the reader.
fn is_absent(cached: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    Ok(cached.get_item(key)?.is_none_or(|v| v.is_none()))
}

/// The evidence of `feature` that the dict lacks and the record cannot tell: the
/// reader fills an absent core field with 0 or an empty list. Absent optional
/// fields are left out, `blocker` from the core names them.
fn missing_core_evidence(
    cached: &Bound<'_, PyDict>,
    blocker: Option<&rs::AugmentBlocker>,
    feature: &str,
) -> PyResult<Vec<&'static str>> {
    let reported = match blocker {
        None => &[][..],
        Some(rs::AugmentBlocker::MissingEvidence(fields)) => fields,
        Some(_) => return Ok(Vec::new()),
    };
    let mut missing = Vec::new();
    for &field in rs::feature_dependency(feature).map_or(&[][..], |dep| dep.required_evidence) {
        if !reported.contains(&field) && is_absent(cached, field)? {
            missing.push(field);
        }
    }
    Ok(missing)
}

/// [`rs::augment_blocker`] that also names the core fields missing in the dict.
fn dict_blocker(cached: &Bound<'_, PyDict>, feature: &str) -> PyResult<Option<rs::AugmentBlocker>> {
    let record = analysis_from_dict(cached)?;
    let blocker = rs::augment_blocker(&record, feature);
    let missing = missing_core_evidence(cached, blocker.as_ref(), feature)?;
    if missing.is_empty() {
        return Ok(blocker);
    }
    let mut fields = match blocker {
        Some(rs::AugmentBlocker::MissingEvidence(fields)) => fields,
        _ => Vec::new(),
    };
    fields.extend(missing);
    Ok(Some(rs::AugmentBlocker::MissingEvidence(fields)))
}

/// Recompute the named features onto a copy of a cached analysis dict —
/// decode-free where the record's evidence allows, via one re-analysis of
/// `audio_path` (at the record's own sample rate) otherwise. See the Rust
/// `sonara::analyze::augment_analysis` docs for the full contract; the Python
/// wrapper in `python/sonara/__init__.py` documents the surface.
#[pyfunction]
#[pyo3(name = "augment_analysis", signature = (cached, features=None, *, audio_path=None, bpm_min=None, bpm_max=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_augment_analysis<'py>(
    py: Python<'py>,
    cached: &Bound<'py, PyDict>,
    features: Option<Vec<String>>,
    audio_path: Option<PathBuf>,
    bpm_min: Option<f32>,
    bpm_max: Option<f32>,
) -> PyResult<Bound<'py, PyDict>> {
    let record = analysis_from_dict(cached)?;
    // The mode is irrelevant here (augment's audio fallback requests an
    // explicit feature list, which overrides any mode), and so is the grid mode
    // (the fallback takes the record's).
    let config = parse_config("compact", None, bpm_min, bpm_max, "sonara")?;
    let names = features.unwrap_or_default();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    for name in &name_refs {
        let blocker = rs::augment_blocker(&record, name);
        let missing = missing_core_evidence(cached, blocker.as_ref(), name)?;
        if !missing.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "cannot calculate {name}: the record lacks {}, which every analysis writes; \
                 analyze the audio again",
                missing.join(", ")
            )));
        }
    }
    let result = py
        .detach(|| rs::augment_analysis(&record, &name_refs, audio_path.as_deref(), &config))
        .into_pyresult()?;
    let d = result_to_dict(py, &result)?;
    // A field the dict lacked and this call did not measure stays absent: written
    // back as the 0 of the reader, it would pass for a measured value next time.
    for (key, value) in result_to_dict(py, &record)? {
        let key: String = key.extract()?;
        if !value.is_none() && is_absent(cached, &key)? && value.eq(d.get_item(&key)?)? {
            d.del_item(&key)?;
        }
    }
    // Segments from before the names do not fit the struct: they come back as stored.
    if result.segments.is_none() {
        if let Some(stored) = cached.get_item("segments")?.filter(|v| !v.is_none()) {
            d.set_item("segments", py.import("copy")?.call_method1("deepcopy", (stored,))?)?;
        }
    }
    Ok(d)
}

/// Can `feature` be recomputed decode-free from this cached analysis dict?
/// `False` for unknown names; `augment_blocker` returns the reason.
#[pyfunction]
#[pyo3(name = "can_augment")]
pub fn py_can_augment(cached: &Bound<'_, PyDict>, feature: &str) -> PyResult<bool> {
    Ok(dict_blocker(cached, feature)?.is_none())
}

/// Why `feature` cannot be recomputed decode-free from this cached analysis
/// dict (a stable descriptive string), or `None` when it can.
#[pyfunction]
#[pyo3(name = "augment_blocker")]
pub fn py_augment_blocker(cached: &Bound<'_, PyDict>, feature: &str) -> PyResult<Option<String>> {
    Ok(dict_blocker(cached, feature)?
        .as_ref()
        .map(blocker_to_string))
}

/// The declared per-feature dependency map, one dict per public feature in
/// canonical order: {name, class, required_evidence, needs_extended,
/// opt_in_only, full_only}. Consumers persisting analyses plan cache
/// freshness on this map.
#[pyfunction]
#[pyo3(name = "feature_dependencies")]
pub fn py_feature_dependencies(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    rs::feature_dependencies()
        .map(|dep| {
            let d = PyDict::new(py);
            d.set_item("name", dep.name)?;
            d.set_item("class", class_name(dep.class))?;
            d.set_item("required_evidence", dep.required_evidence.to_vec())?;
            d.set_item("needs_extended", dep.needs_extended)?;
            d.set_item("opt_in_only", dep.opt_in_only)?;
            d.set_item("full_only", dep.full_only)?;
            Ok(d)
        })
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Record versions a consumer compares stored results against.
    m.add("ANALYSIS_SCHEMA_VERSION", rs::ANALYSIS_SCHEMA_VERSION)?;
    // The values `grid_mode` takes, the default first.
    m.add("GRID_MODES", PyTuple::new(m.py(), rs::GridMode::ALL.iter().map(|mode| mode.as_str()))?)?;
    m.add(
        "FINGERPRINT_VERSION",
        sonara::fingerprint::FINGERPRINT_VERSION,
    )?;
    m.add_function(wrap_pyfunction!(py_analyze_file, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_signal, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_batch, m)?)?;
    // --- fingerprint ---
    m.add_function(wrap_pyfunction!(py_fingerprint_match, m)?)?;
    // --- augment lane ---
    m.add_function(wrap_pyfunction!(py_augment_analysis, m)?)?;
    m.add_function(wrap_pyfunction!(py_can_augment, m)?)?;
    m.add_function(wrap_pyfunction!(py_augment_blocker, m)?)?;
    m.add_function(wrap_pyfunction!(py_feature_dependencies, m)?)?;
    Ok(())
}
