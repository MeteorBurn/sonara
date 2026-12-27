#!/usr/bin/env python3
"""Tests for the opt-in extras, silence offsets and key candidates, and for the printed summary.

These features are opt-in (compact and playlist never enable them) and must
appear in the result dict only in full mode or when requested via `features=[...]`. Runs as a standalone
script (exits nonzero on failure), matching the repo's test convention.
"""

import contextlib
import io
import sys
import numpy as np

import sonara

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


SR = 22050
CAMELOT = {f"{n}{s}" for n in range(1, 13) for s in ("A", "B")}


def tone(freq, dur, amp=0.5):
    t = np.arange(int(dur * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def a_minor_triad(dur=4.0):
    t = np.arange(int(dur * SR)) / SR
    y = (0.5 * np.sin(2 * np.pi * 220.0 * t)
         + 0.4 * np.sin(2 * np.pi * 261.63 * t)
         + 0.35 * np.sin(2 * np.pi * 329.63 * t))
    return y.astype(np.float32)


def signal_with_silence(lead=1.5, mid=3.0, trail=2.25):
    y = np.concatenate([
        np.zeros(int(lead * SR), dtype=np.float32),
        tone(440.0, mid),
        np.zeros(int(trail * SR), dtype=np.float32),
    ])
    return y.astype(np.float32)


# ------------------------------------------------------------
# Opt-in: absent in compact and playlist, present in full
# ------------------------------------------------------------

OPTIN_KEYS = [
    "leading_silence_sec", "trailing_silence_sec", "key_candidates",
]


def test_absent_by_default():
    y = a_minor_triad()
    for mode in ("compact", "playlist"):
        r = sonara.analyze_signal(y, sr=SR, mode=mode)
        for k in OPTIN_KEYS:
            assert k not in r, f"{k} must be absent in mode={mode}"
    r = sonara.analyze_signal(y, sr=SR, mode="full")
    for k in OPTIN_KEYS:
        assert k in r, f"{k} must be present in mode=full"


test("opt-in keys absent in compact/playlist, present in full", test_absent_by_default)


# ------------------------------------------------------------
# Silence
# ------------------------------------------------------------

def test_silence_present_and_bounded():
    y = signal_with_silence()
    r = sonara.analyze_signal(y, sr=SR, features=["silence"])
    assert "leading_silence_sec" in r and "trailing_silence_sec" in r
    lead = r["leading_silence_sec"]
    trail = r["trailing_silence_sec"]
    dur = r["duration_sec"]
    assert 0.0 <= lead <= dur, f"lead {lead} out of [0,{dur}]"
    assert 0.0 <= trail <= dur, f"trail {trail} out of [0,{dur}]"
    assert abs(lead - 1.5) < 0.05, f"lead {lead} != 1.5"
    assert abs(trail - 2.25) < 0.05, f"trail {trail} != 2.25"


def test_silence_no_silence_zero():
    y = tone(440.0, 3.0)
    r = sonara.analyze_signal(y, sr=SR, features=["silence"])
    assert r["leading_silence_sec"] < 0.05
    assert r["trailing_silence_sec"] < 0.05


test("silence present + bounded [0, duration]", test_silence_present_and_bounded)
test("silence ~0 for gapless signal", test_silence_no_silence_zero)


# ------------------------------------------------------------
# Key candidates
# ------------------------------------------------------------

def test_key_candidates_shape_and_consistency():
    y = a_minor_triad()
    r = sonara.analyze_signal(y, sr=SR, features=["key", "key_candidates"])
    assert "key_candidates" in r
    cands = r["key_candidates"]
    assert len(cands) == 3, f"expected 3 candidates, got {len(cands)}"
    scores = []
    for entry in cands:
        key, cam, score = entry
        assert isinstance(key, str) and " " in key
        assert cam in CAMELOT, f"invalid camelot {cam}"
        assert 0.0 <= score <= 1.0 and np.isfinite(score)
        scores.append(score)
    assert scores == sorted(scores, reverse=True), "scores must be descending"
    # candidate[0] consistent with r['key']
    assert cands[0][0] == r["key"], f"{cands[0][0]} != {r['key']}"


def test_key_candidates_camelot_matches_key():
    y = a_minor_triad()
    # Also request key_camelot if a parallel feature exposes it; otherwise just
    # verify the first candidate's camelot is a valid code and pairs with key.
    r = sonara.analyze_signal(y, sr=SR, features=["key", "key_candidates"])
    cands = r["key_candidates"]
    assert cands[0][1] in CAMELOT
    if "key_camelot" in r:
        assert cands[0][1] == r["key_camelot"]


test("key_candidates shape + [0] == key + descending", test_key_candidates_shape_and_consistency)
test("key_candidates[0] camelot valid / matches key_camelot", test_key_candidates_camelot_matches_key)


# ------------------------------------------------------------
# Independence: each opt-in works alone
# ------------------------------------------------------------

def test_independent_optins():
    y = a_minor_triad()
    r_s = sonara.analyze_signal(y, sr=SR, features=["silence"])
    assert "leading_silence_sec" in r_s
    assert "key_candidates" not in r_s and "hpss_percussive_ratio" not in r_s
    r_k = sonara.analyze_signal(y, sr=SR, features=["key_candidates"])
    assert "key_candidates" in r_k
    assert "leading_silence_sec" not in r_k and "hpss_percussive_ratio" not in r_k
    # The chroma and key behind the candidates must not leak.
    assert "key" not in r_k and "chroma_mean" not in r_k
    r_h = sonara.analyze_signal(y, sr=SR, features=["hpss"])
    assert "hpss_percussive_ratio" in r_h
    assert "leading_silence_sec" not in r_h and "key_candidates" not in r_h


test("opt-ins are independent (each alone)", test_independent_optins)


# ------------------------------------------------------------
# Always-present bpm_confidence (0.2.4)
# ------------------------------------------------------------

def test_bpm_confidence_always_present():
    y = a_minor_triad()
    for mode in ("compact", "playlist", "full"):
        r = sonara.analyze_signal(y, sr=SR, mode=mode)
        assert "bpm_confidence" in r, f"bpm_confidence missing in {mode}"
        bc = r["bpm_confidence"]
        assert isinstance(bc, float) and 0.0 <= bc <= 1.0, \
            f"bpm_confidence {bc} out of [0,1] in {mode}"


test("bpm_confidence present + [0,1] in every mode", test_bpm_confidence_always_present)


def test_dissonance_from_peaks_rejects_unequal_lists():
    assert abs(sonara.dissonance_from_peaks([440.0, 466.16], [1.0, 1.0]) - 0.4909) < 1e-3
    try:
        sonara.dissonance_from_peaks([440.0, 466.16], [1.0, 1.0, 1.0])
    except ValueError:
        return
    raise AssertionError("lists of different lengths must raise ValueError")


test("dissonance_from_peaks checks its lists", test_dissonance_from_peaks_rejects_unequal_lists)


# ------------------------------------------------------------
# Printed summary
# ------------------------------------------------------------

def summary(record):
    """The lines of `print()`, by label."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        record.print()
    lines = [line.strip().split("  ", 1) for line in out.getvalue().splitlines() if line.strip()]
    return {line[0]: line[1].strip() if len(line) == 2 else "" for line in lines}


NUMBERS = {  # the label and the end of its line
    "Tuning": "",
    "Rhythm levels": "",
    "Percussive share": "%",
    "Sharpness": " acum",
    "Roughness": " asper",
    "Stereo": "",
    "Sample peak": " dBFS",
    "Crest factor": " dB",
}


def pulsed_triad():
    y = np.tile(a_minor_triad(), 3)
    return y * (np.arange(len(y)) % (SR // 2) < SR // 8)


def test_summary_full():
    y = pulsed_triad()
    r = sonara.analyze_signal(np.stack([y, 0.5 * y]), sr=SR, mode="full", bpm_min=70, bpm_max=180)
    r["tags"] = {"year": 2015, "original_year": 1996}  # analyze_signal reads no tags
    lines = summary(r)
    for label, unit in NUMBERS.items():
        assert label in lines, f"no line {label!r}"
        assert lines[label].endswith(unit), f"{label}: {lines[label]!r}"
    conf = r["tuning_confidence"]
    assert lines["Tuning"] == f"{r['tuning_offset_cents']:+.1f} cents  (conf {conf:.2f})", lines["Tuning"]
    assert f"x2 {r['rhythm_level_double_ratio']:.2f}" in lines["Rhythm levels"], lines["Rhythm levels"]
    assert lines["Original year"] == "1996"
    assert "tempo range 70-180 BPM" in lines["Provenance"], lines["Provenance"]
    assert lines["Beats"] == str(r["n_beats"])


def test_summary_compact():
    lines = summary(sonara.analyze_signal(pulsed_triad(), sr=SR))
    extra = [label for label in (*NUMBERS, "Original year") if label in lines]
    assert not extra, f"lines of features that were not requested: {extra}"
    assert "tempo range" not in lines["Provenance"]


def test_summary_undecided():
    r = sonara.analyze_signal(np.zeros(3 * SR, dtype=np.float32), sr=SR, mode="full")
    assert r["tuning_offset_cents"] is None and r["rhythm_level_double_ratio"] is None
    lines = summary(r)
    assert lines["Tuning"] == f"undecided  (conf {r['tuning_confidence']:.2f})", lines["Tuning"]
    assert lines["Rhythm levels"] == f"undecided  (conf {r['rhythm_level_confidence']:.2f})", lines["Rhythm levels"]
    # a stored record may have lost its nulls
    lines = summary(sonara.TrackAnalysis(
        time_signature="N/A", time_signature_confidence=0.16, tuning_confidence=0.01, rhythm_level_confidence=0.0))
    assert lines["Time signature"] == "undecided  (conf 0.16)", lines["Time signature"]
    assert lines["Tuning"] == "undecided  (conf 0.01)", lines["Tuning"]
    assert lines["Rhythm levels"] == "undecided  (conf 0.00)", lines["Rhythm levels"]


test("print() of a full record shows every number with its unit", test_summary_full)
test("print() of a compact record leaves the rest out", test_summary_compact)
test("print() shows an abstention as undecided", test_summary_undecided)

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print(f"\n{'='*70}")
print(f"  RESULTS: {passed} PASSED, {failed} FAILED out of {passed + failed} tests")
print(f"{'='*70}")
if errors:
    print("\nFailed tests:")
    for name, err in errors:
        print(f"  - {name}: {err}")
sys.exit(1 if failed > 0 else 0)
