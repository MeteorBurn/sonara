#!/usr/bin/env python3
"""A toolbox function answers a wrong argument with ValueError, and always comes back.

One line per wrong argument. The calls that used to run without an end get a process of their own with a time limit; all
other calls run here, so a panic (`PanicException`, no subclass of `Exception`) is caught as what it is. The signal and the
spectrum are made up: these lines are about the arguments, not about the sound.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

import sonara

HERE = Path(__file__).resolve().parent
FLAC = str(HERE.parent / "fixtures" / "tagged.flac")
y = np.sin(np.arange(22050) * 0.1, dtype=np.float32)
D = sonara.stft(y)
P = np.abs(D) ** 2
F = sonara.fft_frequencies(sr=22050, n_fft=2048)
H = np.ones((12, 40), np.float32)
CQ = sonara.cqt(y)
NONE = np.zeros((0, 0), np.complex64)
NO_FRAME = np.zeros((1025, 0), np.complex64)
nan, inf = float("nan"), float("inf")


def with_one(value):
    """The power spectrum with one entry replaced."""
    changed = P.copy()
    changed[5, 3] = value
    return changed


WRONG = [
    # files
    "sonara.load(FLAC, offset=-1.0)",
    "sonara.load(FLAC, offset=nan)",
    "sonara.load(FLAC, offset=inf)",
    "sonara.load(FLAC, duration=-1.0)",
    "sonara.load(FLAC, duration=nan)",
    # harmony
    "sonara.hpcp(sonara.power_to_db(P), F)",
    "sonara.hpcp(with_one(nan), F)",
    "sonara.hpcp(with_one(inf), F)",
    "sonara.hpcp(P, F[:100])",
    "sonara.dissonance(sonara.power_to_db(P), F)",
    "sonara.dissonance(with_one(nan), F)",
    "sonara.dissonance(P, F[:100])",
    "sonara.chords_from_frames(H[:6])",
    "sonara.chords_from_beats(H[:6], [0, 20])",
    # pitch
    "sonara.pyin(y, fmin=65.0, fmax=2000.0, sr=0)",
    "sonara.pyin(y, fmin=0.0, fmax=2000.0)",
    "sonara.pyin(y, fmin=nan, fmax=2000.0)",
    "sonara.pyin(y, fmin=1e-38, fmax=2000.0)",
    "sonara.pyin(y, fmin=2000.0, fmax=65.0)",
    "sonara.pyin(y, fmin=65.0, fmax=11026.0)",
    # spectra
    "sonara.phase_vocoder(D, rate=0.0)",
    "sonara.phase_vocoder(D, rate=-1.0)",
    "sonara.phase_vocoder(D, rate=nan)",
    "sonara.phase_vocoder(D, rate=inf)",
    "sonara.phase_vocoder(NONE, rate=1.0)",
    "sonara.phase_vocoder(NO_FRAME, rate=1.0)",
    "sonara.istft(NONE)",
    "sonara.istft(NO_FRAME)",
    "sonara.istft(D, hop_length=0)",
    # constant-Q
    "sonara.cqt(y, fmin=0.0)",
    "sonara.cqt(y, fmin=-5.0)",
    "sonara.cqt(y, fmin=nan)",
    "sonara.vqt(y, fmin=0.0)",
    "sonara.icqt(CQ, fmin=0.0)",
    "sonara.icqt(CQ, bins_per_octave=0)",
    "sonara.icqt(NONE)",
    "sonara.icqt(CQ, hop_length=0)",
    "sonara.icqt(CQ * nan)",
    "sonara.icqt(CQ[:, :0])",
    "sonara.cqt(y, sr=8000, n_bins=84)",
    "sonara.vqt(y, sr=8000, n_bins=84)",
    "sonara.vqt(y, gamma=-1.0)",
    "sonara.vqt(y, filter_scale=0.0)",
    "sonara.vqt(y, intervals=[])",
    "sonara.vqt(y, intervals=[1.0, 1.5, 2.0])",
    "sonara.vqt(y, intervals=[1.0, 1.5, 1.5])",
    "sonara.vqt(y, intervals=[1.0, nan, 1.5])",
    "sonara.vqt(y, intervals='unknown')",
    # pitch_to_chroma
    "sonara.pitch_to_chroma(0)",
    "sonara.pitch_to_chroma(252, bins_per_octave=0)",
    "sonara.pitch_to_chroma(252, n_chroma=0)",
    "sonara.pitch_to_chroma(252, bins_per_octave=36, n_chroma=10)",
    "sonara.pitch_to_chroma(252, fmin=0.0)",
    "sonara.pitch_to_chroma(252, fmin=nan)",
    "sonara.pitch_to_chroma(252, base='H')",
    "sonara.pitch_to_chroma(252, base=12)",
    # chroma_cqt / chroma_cens / chroma_vqt / tonnetz
    "sonara.chroma_cqt()",
    "sonara.chroma_cqt(C=np.zeros((0, 0), np.float32))",
    "sonara.chroma_cqt(C=-np.ones((24, 5), np.float32), bins_per_octave=12)",
    "sonara.chroma_cqt(C=np.full((24, 5), nan, np.float32), bins_per_octave=12)",
    "sonara.chroma_cqt(y=y, norm='l3')",
    "sonara.chroma_cqt(y=y, hop_length=0)",
    "sonara.chroma_cqt(y=y, n_octaves=0)",
    "sonara.chroma_cqt(y=y, bins_per_octave=0)",
    "sonara.chroma_cqt(y=y, fmin=0.0)",
    "sonara.chroma_cens()",
    "sonara.chroma_cens(y=y, n_chroma=24, bins_per_octave=24)",
    "sonara.chroma_cens(y=y, win_len_smooth=0)",
    "sonara.chroma_cens(y=y, win_len_smooth=40)",
    "sonara.chroma_cens(y=y, norm='bad')",
    "sonara.chroma_vqt(intervals='equal')",
    "sonara.chroma_vqt(y=y, intervals='bad')",
    "sonara.chroma_vqt(y=y, intervals=[1.0, 2.0])",
    "sonara.chroma_vqt(y=y, intervals='ji5', gamma=-1.0)",
    "sonara.tonnetz()",
    "sonara.tonnetz(chroma=np.zeros((0, 0), np.float32))",
    "sonara.tonnetz(chroma=np.ones((10, 4), np.float32))",
    "sonara.tonnetz(chroma=-np.ones((12, 4), np.float32))",
    "sonara.tonnetz(chroma=np.full((12, 4), nan, np.float32))",
]
WRONG_WITHOUT_AN_END = [
    "sonara.cqt(y, bins_per_octave=0)",
    "sonara.vqt(y, bins_per_octave=0)",
    "sonara.pyin(y, fmin=65.0, fmax=1e38)",
    "sonara.pyin(y, fmin=1e-3, fmax=1e9)",
    "sonara.stream_with_resample(FLAC, block_length=0)",
    "sonara.stream_with_resample(FLAC, hop_length=0)",
]
# These have an answer, and used not to give it.
RIGHT = {
    "np.isfinite(sonara.phase_vocoder(D, rate=1e30)).all()": False,
    "np.array_equal(sonara.hpcp(P[::2], F[::2]), sonara.hpcp(P[::2].copy(), F[::2].copy()))": False,
    "sonara.dissonance(P[::2], F[::2]) == sonara.dissonance(P[::2].copy(), F[::2].copy())": False,
    "sonara.load(FLAC, offset=0.1, duration=inf)[0].shape == sonara.load(FLAC, offset=0.1)[0].shape": False,
    "sonara.load(FLAC, offset=0.1, duration=1e30)[0].shape == sonara.load(FLAC, offset=0.1)[0].shape": False,
    "sonara.interval_to_fjs(inf) == sonara.interval_to_fjs(-1.0) == ''": True,
    "sonara.hz_to_fjs(inf) == sonara.hz_to_fjs(1e-38, ref_freq=1e38) == ''": True,
    "np.all(np.diff(sonara.pythagorean_intervals(bins_per_octave=440)) >= 0)": True,
    "len(sonara.pythagorean_intervals(bins_per_octave=440)) == 440": True,
    "int(np.argmax(sonara.pitch_to_chroma(252, fmin=55.0)[:, 0])) == 9": False,
    "int(np.argmax(sonara.pitch_to_chroma(252, fmin=55.0, base='A')[:, 0])) == 0": False,
    "list(np.argmax(sonara.pitch_to_chroma(6, bins_per_octave=36, fmin=32.70319566257483 * 2**(1/36)), axis=0)) == [0, 1, 1, 1, 2, 2]": False,
    "np.array_equal(sonara.chroma_vqt(y=y, intervals='equal', bins_per_octave=12, gamma=0.0, fmin=55.0), sonara.chroma_cqt(y=y, bins_per_octave=12, n_chroma=12, fmin=55.0))": False,
    "np.allclose(sonara.tonnetz(chroma=np.eye(12, dtype=np.float32)[:, [9]]), [[1.0], [0.0], [-1.0], [0.0], [0.0], [0.5]], atol=1e-6)": False,
    "all(callable(getattr(sonara.feature, n)) and callable(getattr(sonara, n)) for n in ('chroma_cqt', 'chroma_cens', 'chroma_vqt', 'tonnetz'))": False,
}

passed = 0
errors = []


def run(call, alone, check):
    """`check(outcome)` of a call: its value, or the exception it ended with."""
    global passed
    if alone:
        code = f"from test_toolbox_arguments import *; {check.__name__}(outcome({call!r}))"
        try:
            done = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=5)
            problem = done.returncode and (done.stderr.strip().splitlines() or ["the process died"])[-1]
        except subprocess.TimeoutExpired:
            problem = "no answer within 5 s"
    else:
        try:
            problem = check(outcome(call))
        except AssertionError as e:
            problem = str(e)
    if problem:
        errors.append(call)
        print(f"  FAIL  {call}: {problem}")
    else:
        passed += 1
        print(f"  PASS  {call}")


def outcome(call):
    try:
        return eval(call, globals())
    except BaseException as e:  # a panic is no Exception
        return e


def is_value_error(result):
    assert isinstance(result, ValueError), f"{type(result).__name__}: {str(result)[:80]!r}"


def is_true(result):
    assert not isinstance(result, BaseException) and bool(result), repr(result)[:100]


if __name__ == "__main__":
    for line in WRONG:
        run(line, False, is_value_error)
    for line in WRONG_WITHOUT_AN_END:
        run(line, True, is_value_error)
    for line, alone in RIGHT.items():
        run(line, alone, is_true)
    print("=" * 70)
    print(f"  RESULTS: {passed} PASSED, {len(errors)} FAILED out of {passed + len(errors)} tests")
    print("=" * 70)
    sys.exit(bool(errors))