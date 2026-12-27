"""Sonara: High-performance audio analysis library for music information retrieval."""

from sonara._sonara import *  # noqa: F401, F403
from sonara._sonara import __version__  # noqa: F401 — sourced from Cargo.toml
from sonara._sonara import (
    analyze_file as _analyze_file,
    analyze_signal as _analyze_signal,
    analyze_batch as _analyze_batch,
    # --- augment lane ---
    augment_analysis as _augment_analysis,
    # --- similarity ---
    similarity as _similarity,
)
from sonara._sonara import (  # noqa: F401 — augment lane introspection
    augment_blocker,
    can_augment,
    feature_dependencies,
)
from sonara._sonara import fingerprint_match  # noqa: F401 — duplicate detection
from sonara._result import TrackAnalysis


def _register_extension_submodules():
    """Make `import sonara.feature` / `from sonara.core import ...` work.

    PyO3's `add_submodule` exposes the extension's submodules (`core`, `effects`,
    `feature`, `util`) only as attributes and leaves them out of `sys.modules`,
    so dotted imports failed while `sonara.feature.tempo` worked.
    """
    import sys
    from types import ModuleType

    from sonara import _sonara

    for name, module in vars(_sonara).items():
        if isinstance(module, ModuleType):
            # setdefault: never shadow a real module of this package.
            sys.modules.setdefault(f"{__name__}.{name}", module)


_register_extension_submodules()


def __getattr__(name):
    # `sonara.display` pulls in matplotlib: load it on first use, not on
    # `import sonara`. A plain import statement keeps it visible to bundlers.
    if name == "display":
        import sonara.display as module

        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return [*globals(), "display"]


def analyze_file(path, *, sr=22050, mode="compact", features=None, bpm_min=None, bpm_max=None, grid_mode="sonara"):
    """Analyze an audio file and return a `TrackAnalysis` (dict subclass with `.print()`).

    ``features`` selects features explicitly (overriding ``mode``). The opt-in
    features are computed by ``mode="full"`` or by naming them in ``features``;
    ``compact`` and ``playlist`` leave them out: ``beatgrid``, ``hpss``,
    ``structure``, ``bar_levels``, ``embedding``,
    ``psychoacoustics``, ``fingerprint``, ``loudness``, ``native_dynamics``,
    ``amplitude_envelope``, ``stereo_field``, ``silence``, ``key_candidates``,
    and the file-only ``tags``.

    ``grid_mode`` picks the algorithm behind ``bpm``, ``beats`` and everything
    counted on them, as ``mode`` picks the descriptors: ``"sonara"`` (the
    default), ``"normal"``, ``"dynamic"`` (follows a tempo that changes),
    ``"high_precision"`` (with madmom's downbeat network),
    ``"high_precision_dynamic"`` or ``"high_precision_auto"``.
    """
    return TrackAnalysis(_analyze_file(
        path, sr=sr, mode=mode, features=features, bpm_min=bpm_min, bpm_max=bpm_max,
        grid_mode=grid_mode,
    ))


def analyze_signal(y, *, sr=22050, target_sr=None, mode="compact", features=None, bpm_min=None, bpm_max=None, grid_mode="sonara"):
    """Analyze a signal array and return a `TrackAnalysis` (dict subclass with `.print()`).

    ``y`` is audio as floating-point samples in ``[-1, 1]``: a 1-D array
    (mono) or a 2-D array shaped ``(channels, samples)``. Integer samples
    (such as 16-bit PCM) raise ``TypeError``; a 2-D array with more channels
    than samples raises ``ValueError`` (it is ``(samples, channels)`` and
    needs transposing). Do not modify ``y`` from another thread until the call returns.

    ``sr`` is the sample rate of ``y``. ``target_sr`` is the rate the analysis
    runs at; ``None`` analyzes at ``sr``. Loudness, dynamics and the stereo
    field are measured on the channels of ``y`` at ``sr``; the rest is
    computed on the mono mix (the mean of the channels) resampled to
    ``target_sr``. The result carries ``native_sample_rate`` (``sr``) and
    ``native_channels``.

    The grids other than ``"sonara"`` (``grid_mode``, see ``analyze_file``) are made from the
    channels of ``y`` at ``sr``: pass the signal at its own rate and let
    ``target_sr`` lower it.
    """
    return TrackAnalysis(_analyze_signal(
        y, sr=sr, target_sr=target_sr, mode=mode, features=features, bpm_min=bpm_min, bpm_max=bpm_max,
        grid_mode=grid_mode,
    ))


def analyze_batch(paths, *, sr=22050, mode="compact", features=None, bpm_min=None, bpm_max=None, grid_mode="sonara", progress=None):
    """Analyze a list of audio files in parallel; returns a `list[TrackAnalysis]`.

    Errors are isolated per file: the returned list has exactly one entry per
    input path, in the same order as ``paths``, and every entry carries its
    input ``path``. A file that fails to decode does
    not abort the batch — instead its entry is a failure ``TrackAnalysis`` with
    ``path``, ``error`` (human-readable, includes container/codec and cause) and
    ``error_kind`` (a short stable category such as ``"decode"``, ``"io"`` or
    ``"unsupported_format"``). Use ``result.failed`` to distinguish them.

    Settings that apply to every file are checked before any file is read and
    raise ``ValueError``: an unknown ``mode``, ``grid_mode`` or feature name, ``bpm_min``
    without ``bpm_max`` (or an invalid range).

    ``progress``, if given, must be callable and is invoked as
    ``progress(done, total)`` in the calling thread after **each** file finishes (success or
    failure). ``done`` counts 1, 2, 3 up to ``total == len(paths)`` in *completion order* (not
    input order). A raising/broken callback never aborts the batch — its ``Exception`` is
    swallowed (per-file isolation is a contract); any other, such as ``KeyboardInterrupt``,
    ends the calls and is raised after the last file, without the results. ``progress=None`` (the
    default) runs the original zero-overhead path. Both paths release the GIL during the analysis.
    """
    return [
        TrackAnalysis(r)
        for r in _analyze_batch(
            paths, sr=sr, mode=mode, features=features, bpm_min=bpm_min, bpm_max=bpm_max,
            grid_mode=grid_mode, progress=progress,
        )
    ]


# --- augment lane ---
def augment_analysis(cached, features=None, *, audio_path=None, bpm_min=None, bpm_max=None):
    """Recompute named features onto a copy of a cached analysis dict.

    ``cached`` is a ``TrackAnalysis`` (or plain dict of the same shape, e.g.
    loaded back from JSON). Returns a new ``TrackAnalysis``; the input is never
    mutated, and fields you did not ask about are never cleared.

    Feature names are case-insensitive; an unknown name raises ``ValueError``
    (no silent fallback). Decode-free features (``feature_dependencies()``
    class ``"scalars"``/``"embedding"`` with all ``required_evidence`` fields
    present on this record — see ``can_augment``/``augment_blocker``) are
    recomputed from the cached fields alone, reproducing the standalone meaning
    of the feature. Anything else (class ``"audio"``/``"frame_curves"``, or
    missing evidence) needs the audio again: pass ``audio_path`` to enable one
    re-analysis at the record's own ``provenance.sample_rate`` computing exactly
    the blocked features; without it the call raises ``ValueError`` naming
    each blocked feature and why.

    A record whose ``provenance.schema_version`` differs from this build's
    schema raises ``ValueError`` (augmenting would mix field eras —
    re-analyze instead), as does a recorded ``embedding_version`` differing
    from ``sonara.SIMILARITY_VERSION`` for embedding-consuming requests.
    So does a feature calculated from a field that every analysis writes and
    this record lacks. The re-analysis uses the tempo range of the record;
    ``bpm_min``/``bpm_max`` here have no effect. ``provenance.requested_features``
    becomes the union of the record's request and the augmented names.
    """
    return TrackAnalysis(_augment_analysis(
        cached, features, audio_path=audio_path, bpm_min=bpm_min, bpm_max=bpm_max,
    ))


# --- similarity ---
def _as_embedding(x):
    """Extract an embedding vector (list of float) from a TrackAnalysis dict or
    accept a raw vector (list / numpy array) as-is. Returns (vector, schema_version)."""
    # Mapping (TrackAnalysis is a dict subclass) → pull the stored embedding.
    if isinstance(x, dict):
        if x.get("embedding") is None:
            raise ValueError(
                "TrackAnalysis has no 'embedding'; analyze with "
                "features=['embedding'] to compute the similarity vector"
            )
        version = x.get("embedding_version")
        if version is not None and version != SIMILARITY_VERSION:
            raise ValueError(
                f"embedding_version {version!r} does not match this build's "
                f"SIMILARITY_VERSION {SIMILARITY_VERSION}; re-analyze the audio"
            )
        return list(x["embedding"]), (x.get("provenance") or {}).get("schema_version")
    # Raw vector (list, tuple, or numpy array).
    return [float(v) for v in x], None


def similarity(a, b, *, profile="default"):
    """Similarity of two tracks in ``[0, 1]`` (higher = more similar).

    Accepts two ``TrackAnalysis`` results (analyzed with
    ``features=['embedding']``) or two raw embedding vectors (lists / numpy
    arrays). Uses a weighted, normalized Euclidean metric over the hand-crafted
    similarity vector; identical inputs return ``1.0``.

    ``profile`` selects the distance-time weight table: ``"default"`` (the
    historical balanced metric) or ``"timbre"`` (spectral texture dominates;
    tempo demoted, so neighbors share sonic style). Profiles never
    change the stored vector — see ``sonara.SIMILARITY_PROFILES`` for the
    name → weight-table-version map. Unknown names raise ``ValueError``.

    Raises ``ValueError`` if a dict input carries an ``embedding_version`` other
    than ``sonara.SIMILARITY_VERSION``, if two dict inputs carry different
    ``provenance.schema_version`` values (their vectors are not comparable), if
    the two vectors differ in length, or if either holds a non-finite value.
    """
    va, schema_a = _as_embedding(a)
    vb, schema_b = _as_embedding(b)
    if schema_a is not None and schema_b is not None and schema_a != schema_b:
        raise ValueError(
            f"schema_version mismatch ({schema_a!r} != {schema_b!r}); the embeddings are "
            "built from differently measured values: re-analyze the older record"
        )
    return _similarity(va, vb, profile=profile)


# Last on purpose: `from sonara import *` exports every public name defined
# above plus the lazily loaded `display`, as it did before the lazy load.
__all__ = [name for name in __dir__() if not name.startswith("_")]
