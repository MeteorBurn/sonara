#!/usr/bin/env python3
"""Every public function is named by some script of this folder.

The first test finds the functions that no script names. The table calls the ones no other script
calls, once each with ordinary arguments, and checks the kind and the shape of the result and that
it is finite. It says nothing about the values: they belong to the test of the function.
"""

import inspect
import re
import sys
from pathlib import Path

import numpy as np

import sonara

HERE = Path(__file__).resolve().parent
FLAC = HERE.parent / "fixtures" / "tagged.flac"

passed = 0
failed = 0
errors = []


def test(name, fn):
    global passed, failed
    try:
        fn()
        passed += 1
        print(f"  PASS  {name}")
    except Exception as e:
        failed += 1
        errors.append((name, str(e)))
        print(f"  FAIL  {name}: {e}")


def test_every_function_is_named():
    public = {
        name for module in (sonara, sonara.feature) for name, value in vars(module).items()
        if callable(value) and not inspect.isclass(value) and not name.startswith("_")
    }
    scripts = "\n".join(path.read_text(encoding="utf-8") for path in HERE.glob("test_*.py"))
    named = set(re.findall(r"\bsonara\.(?:feature\.)?(\w+)", scripts))
    assert not public - named, f"no script names {sorted(public - named)}: add a line to the table"


test("every public function is named by a script", test_every_function_is_named)

SR = 22050
t = np.arange(10 * SR) / SR
noise = np.random.default_rng(0).standard_normal(len(t))
y = (0.5 * np.sin(2 * np.pi * 440 * t) * (t % 0.5 < 0.25) + 0.01 * noise).astype(np.float32)
short = y[: 2 * SR]
POWER = np.abs(sonara.stft(short)) ** 2
BINS, FRAMES = POWER.shape
FREQS = sonara.fft_frequencies()
CQT = sonara.cqt(short)
HPCP = sonara.hpcp(POWER, FREQS)
METROGRAM = sonara.feature.metrogram(y=y)  # needs 384 frames, about 9 s

# The name, the call, the type of its result and the shape; None is any length above 0
CALLS = [
    # audio and files
    ("to_mono", lambda: sonara.to_mono(np.stack([short, short])), np.ndarray, (len(short),)),
    ("resample", lambda: sonara.resample(short, orig_sr=SR, target_sr=16000), np.ndarray, (None,)),
    ("get_duration", lambda: sonara.get_duration(FLAC), float, ()),
    ("get_samplerate", lambda: sonara.get_samplerate(FLAC), int, ()),
    ("stream_with_resample", lambda: sonara.stream_with_resample(FLAC), list, (1, None)),
    # spectra
    ("db_to_power", lambda: sonara.db_to_power(sonara.power_to_db(POWER)), np.ndarray, (BINS, FRAMES)),
    ("db_to_amplitude", lambda: sonara.db_to_amplitude(sonara.amplitude_to_db(POWER)), np.ndarray, (BINS, FRAMES)),
    ("griffinlim", lambda: sonara.griffinlim(np.sqrt(POWER), n_iter=2), np.ndarray, (None,)),
    ("pcen", lambda: sonara.pcen(POWER), np.ndarray, (BINS, FRAMES)),
    ("perceptual_weighting", lambda: sonara.perceptual_weighting(sonara.power_to_db(POWER)[1:], FREQS[1:]), np.ndarray, (BINS - 1, FRAMES)),
    ("icqt", lambda: sonara.icqt(CQT), np.ndarray, (None,)),
    ("griffinlim_cqt", lambda: sonara.griffinlim_cqt(np.abs(CQT), n_iter=2), np.ndarray, (None,)),
    # pitch and harmonics
    ("pitch_tuning", lambda: sonara.pitch_tuning([440.0, 442.0]), float, ()),
    ("salience", lambda: sonara.salience(POWER, FREQS, harmonics=[1, 2]), np.ndarray, (BINS, FRAMES)),
    ("interp_harmonics", lambda: sonara.interp_harmonics(POWER, FREQS, harmonics=[1.0, 2.0]), np.ndarray, (2 * BINS, FRAMES)),
    ("f0_harmonics", lambda: sonara.f0_harmonics(POWER, FREQS, np.full(FRAMES, 440.0), harmonics=[1.0, 2.0]),
     np.ndarray, (2, FRAMES)),
    # conversions, weighting and notation; the weights in dB are not finite at 0 Hz
    ("note_to_midi", lambda: sonara.note_to_midi("C#4"), float, ()),
    ("fourier_tempo_frequencies", lambda: sonara.fourier_tempo_frequencies(), np.ndarray, (193,)),
    ("blocks_to_samples", lambda: sonara.blocks_to_samples([0, 1], block_length=4), list, (2,)),
    ("blocks_to_time", lambda: sonara.blocks_to_time([0, 1], block_length=4), list, (2,)),
    ("frequency_weighting", lambda: sonara.frequency_weighting(FREQS[1:]), np.ndarray, (BINS - 1,)),
    ("multi_frequency_weighting", lambda: sonara.multi_frequency_weighting(FREQS[1:], ["A", "C"]), np.ndarray, (2, BINS - 1)),
    ("mela_to_degrees", lambda: sonara.mela_to_degrees(29), list, (7,)),
    ("interval_frequencies", lambda: sonara.interval_frequencies(12, intervals=[1.0, 1.5]), np.ndarray, (12,)),
    ("plimit_intervals", lambda: sonara.plimit_intervals(), np.ndarray, (12,)),
    # onsets, tempo and effects
    ("onset_strength_method", lambda: sonara.onset_strength_method(short), np.ndarray, (None,)),
    ("tempo_curve", lambda: sonara.tempo_curve([0, 40, 80, 120]), list, (3,)),
    ("tempo_variability", lambda: sonara.tempo_variability([120.0, 121.0, 119.0]), float, ()),
    ("metrogram", lambda: METROGRAM, np.ndarray, (None, None)),
    ("detect_time_signature", lambda: sonara.feature.detect_time_signature(METROGRAM)[0], str, ()),
    ("detect_time_signature", lambda: sonara.feature.detect_time_signature(METROGRAM)[1], float, ()),
    ("trim", lambda: sonara.trim(short)[0], np.ndarray, (None,)),
    ("trim", lambda: sonara.trim(short)[1], tuple, (2,)),
    ("split", lambda: sonara.split(y, top_db=20), list, (None, 2)),
    ("split_with_constraints", lambda: sonara.split_with_constraints(y, top_db=20), list, (None, 2)),
    ("melody_separate", lambda: sonara.melody_separate(short), tuple, (2, None)),
    # tonal
    ("pitch_to_chroma", lambda: sonara.pitch_to_chroma(252), np.ndarray, (12, 252)),
    ("chroma_cqt", lambda: sonara.chroma_cqt(y=short), np.ndarray, (12, None)),
    ("chroma_cens", lambda: sonara.chroma_cens(y=short), np.ndarray, (12, None)),
    ("chroma_vqt", lambda: sonara.chroma_vqt(y=short, intervals="ji5"), np.ndarray, (12, None)),
    ("tonnetz", lambda: sonara.tonnetz(y=short), np.ndarray, (6, None)),
    ("hpcp", lambda: HPCP, np.ndarray, (12, FRAMES)),
    ("chords_from_beats", lambda: sonara.chords_from_beats(HPCP, [0, 20, 40, 60]), list, (None,)),
    ("chords_from_frames", lambda: sonara.chords_from_frames(HPCP), list, (None,)),
    ("chord_descriptors", lambda: list(sonara.chord_descriptors(["A", "A", "E"], 4.0)), list, (3,)),
    ("dissonance", lambda: sonara.dissonance(POWER, FREQS), float, ()),
    # structure, recurrence, filters, feature utils, sequence, util
    ("checkerboard_kernel", lambda: sonara.checkerboard_kernel(15), np.ndarray, (15, 15)),
    ("diagonal_filter", lambda: sonara.diagonal_filter("hann", 11, slope=1.5), np.ndarray, (None, None)),
    ("delta", lambda: sonara.delta(HPCP), np.ndarray, (12, FRAMES)),
    ("stack_memory", lambda: sonara.stack_memory(HPCP, n_steps=3, delay=2), np.ndarray, (36, FRAMES)),
    ("diagonal_convolve", lambda: sonara.diagonal_convolve(np.eye(20, dtype=np.float32), sonara.checkerboard_kernel(5)), np.ndarray, (20,)),
    ("recurrence_novelty", lambda: sonara.recurrence_novelty(np.eye(32, dtype=np.float32), kernel_size=9), np.ndarray, (32,)),
    ("agglomerative", lambda: sonara.agglomerative(HPCP, 4), np.ndarray, (4,)),
    ("subsegment", lambda: sonara.subsegment(HPCP, [0, FRAMES // 2], n_segments=2), np.ndarray, (None,)),
    ("recurrence_matrix", lambda: sonara.recurrence_matrix(HPCP[:, :24], mode="affinity"), np.ndarray, (24, 24)),
    ("cross_similarity", lambda: sonara.cross_similarity(HPCP[:, :16], HPCP[:, :12], mode="affinity"), np.ndarray, (12, 16)),
    ("recurrence_to_lag", lambda: sonara.recurrence_to_lag(np.eye(10, dtype=np.float32)), np.ndarray, (20, 10)),
    ("lag_to_recurrence", lambda: sonara.lag_to_recurrence(sonara.recurrence_to_lag(np.eye(10, dtype=np.float32))), np.ndarray, (10, 10)),
    ("timelag_filter", lambda: sonara.timelag_filter(np.eye(10, dtype=np.float32), lambda x: x), np.ndarray, (10, 10)),
    ("path_enhance", lambda: sonara.path_enhance(np.eye(16, dtype=np.float32), 7), np.ndarray, (16, 16)),
    ("shear", lambda: sonara.shear(np.eye(8, dtype=np.float32)), np.ndarray, (8, 8)),
    ("fill_off_diagonal", lambda: sonara.fill_off_diagonal(np.ones((8, 8), dtype=np.float32), radius=0.25, value=0.0), np.ndarray, (8, 8)),
    ("dtw", lambda: sonara.dtw(np.ones((8, 8), dtype=np.float32))[0], np.ndarray, (8, 8)),
    ("dtw_backtracking", lambda: sonara.dtw_backtracking(sonara.dtw(np.ones((8, 8), dtype=np.float32))[0]), np.ndarray, (None, 2)),
    ("path_to_steps", lambda: sonara.path_to_steps(sonara.dtw(np.ones((8, 8), dtype=np.float32))[1]), np.ndarray, (8,)),
    ("rqa", lambda: sonara.rqa(np.eye(8, dtype=np.float32))[0], np.ndarray, (8, 8)),
    ("viterbi", lambda: sonara.viterbi(np.zeros((3, 10), dtype=np.float32), np.log(sonara.transition_uniform(3))), np.ndarray, (10,)),
    ("viterbi_discriminative", lambda: sonara.viterbi_discriminative(np.zeros((3, 10), dtype=np.float32), np.log(sonara.transition_uniform(3))), np.ndarray, (10,)),
    ("viterbi_binary", lambda: sonara.viterbi_binary(np.zeros((2, 10), dtype=np.float32), np.log(sonara.transition_uniform(2))), np.ndarray, (10,)),
    ("transition_uniform", lambda: sonara.transition_uniform(4), np.ndarray, (4, 4)),
    ("transition_loop", lambda: sonara.transition_loop(4, 0.8), np.ndarray, (4, 4)),
    ("transition_cycle", lambda: sonara.transition_cycle(4, 0.8), np.ndarray, (4, 4)),
    ("transition_local", lambda: sonara.transition_local(5, 3), np.ndarray, (5, 5)),
    # rhythm, onset, peak_pick
    ("tempogram", lambda: sonara.feature.tempogram(y=y), np.ndarray, (384, None)),
    ("fourier_tempogram", lambda: sonara.feature.fourier_tempogram(y=y), np.ndarray, (193, None)),
    ("hybrid_tempogram", lambda: sonara.feature.hybrid_tempogram(y=y), np.ndarray, (193, None)),
    ("tempogram_ratio", lambda: sonara.feature.tempogram_ratio(sonara.feature.tempogram(y=y)), np.ndarray, (3, None)),
    ("plp", lambda: sonara.plp(short), np.ndarray, (None,)),
    ("onset_strength_multi", lambda: sonara.onset_strength_multi(short, max_size=3, detrend=True), np.ndarray, (1, None)),
    ("peak_pick", lambda: sonara.peak_pick(sonara.onset_strength(short), delta=0.1, method="dp_value"), np.ndarray, (None,)),
    # libfmp filterbanks & spectrograms
    ("frequency_filterbank", lambda: sonara.frequency_filterbank(sonara.fft_frequencies(), [100.0, 200.0, 400.0]), np.ndarray, (3, 1025)),
    ("logfrequency", lambda: sonara.logfrequency(bins_per_octave=24), np.ndarray, (202, 1025)),
    ("pitch_filterbank", lambda: sonara.pitch_filterbank(), np.ndarray, (128, 1025)),
    ("logfrequency_spectrogram", lambda: sonara.feature.logfrequency_spectrogram(y=short, bins_per_octave=24), np.ndarray, (202, None)),
    ("pitch_spectrogram", lambda: sonara.feature.pitch_spectrogram(y=short), np.ndarray, (128, None)),
    ("pitch_basis", lambda: sonara.pitch_basis(), np.ndarray, (1025, 89)),
    ("semitone_filterbank", lambda: sonara.semitone_filterbank()[1], np.ndarray, (85,)),
    ("hpss", lambda: sonara.decompose.hpss(POWER)[0], np.ndarray, (1025, FRAMES)),
    ("decompose_nmf", lambda: sonara.decompose.decompose_nmf(POWER[:32, :16], n_components=4, n_iter=10)[0], np.ndarray, (32, 4)),
    ("pitch_nmf", lambda: sonara.decompose.pitch_nmf(np.sqrt(POWER)[:, :16], max_iter=10)[1], np.ndarray, (89, 16)),
    ("nn_filter", lambda: sonara.decompose.nn_filter(HPCP[:, :24], aggregate="median", k=5), np.ndarray, (12, 24)),
    ("iirt", lambda: sonara.iirt(y), np.ndarray, (85, None)),
]


def check(call, kind, shape):
    result = call()
    assert type(result) is kind, f"{type(result).__name__}, expected {kind.__name__}"
    values = np.asarray(result)
    fits = len(values.shape) == len(shape) and all(
        n == m if m is not None else n > 0 for n, m in zip(values.shape, shape))
    assert fits, f"shape {values.shape}, expected {shape}"
    assert values.dtype.kind == "U" or np.isfinite(values).all(), "not finite"


for name, call, kind, shape in CALLS:
    test(name, lambda: check(call, kind, shape))


def check_exports():
    exports = sonara._sonara.__all__
    dups = sorted({name for name in exports if exports.count(name) > 1})
    assert not dups, f"duplicate entries in sonara._sonara.__all__: {dups}"
    for name in (
        "__version__",
        "augment_blocker",
        "can_augment",
        "feature_dependencies",
        "fingerprint_match",
    ):
        assert hasattr(sonara, name), f"{name!r} missing from sonara"


test("_sonara.__all__ unique and exports present", check_exports)

print(f"\n{'='*70}")
print(f"  RESULTS: {passed} PASSED, {failed} FAILED out of {passed + failed} tests")
print(f"{'='*70}")
if errors:
    print("\nFailed tests:")
    for name, err in errors:
        print(f"  - {name}: {err}")
sys.exit(1 if failed > 0 else 0)
