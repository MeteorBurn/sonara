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