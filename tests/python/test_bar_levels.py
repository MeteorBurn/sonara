#!/usr/bin/env python3
"""Bar levels at the Python boundary: four lists in step with `downbeats`, opt-in,
absent without bars."""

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


print("=" * 70)
print("  Testing sonara bar levels (opt-in)")
print("=" * 70)

SR = 22050
KEYS = {"bar_low_db", "bar_mid_db", "bar_high_db", "bar_percussive_db"}

# 20 s of a held tone with a click every half second.
_t = np.arange(20 * SR) / SR
_y = (0.2 * np.sin(2 * np.pi * 220.0 * _t)).astype(np.float32)
_y[SR // 4::SR // 2] = 0.9


def _in_step_with_downbeats():
    rec = sonara.analyze_signal(_y, sr=SR, features=["beatgrid", "bar_levels"])
    bars = len(rec["downbeats"])
    assert bars > 1, bars
    for key in KEYS:
        assert isinstance(rec[key], list) and len(rec[key]) == bars, (key, rec[key])
        assert all(type(level) is float for level in rec[key]), (key, rec[key])

    alone = sonara.analyze_signal(_y, sr=SR, features=["bar_levels"])
    assert {k: alone[k] for k in KEYS} == {k: rec[k] for k in KEYS}
    leaked = {"downbeats", "four_bar_starts", "hpss_percussive_ratio"} & set(alone)
    assert not leaked, leaked


test("one float per downbeat, and the same levels when requested alone", _in_step_with_downbeats)


def _opt_in():
    for mode in ("compact", "playlist"):
        assert not KEYS & set(sonara.analyze_signal(_y, sr=SR, mode=mode)), mode
    assert KEYS <= set(sonara.analyze_signal(_y, sr=SR, mode="full"))


test("absent in compact and playlist, present in full", _opt_in)


def _absent_for_silence():
    rec = sonara.analyze_signal(np.zeros(_t.size, dtype=np.float32), sr=SR, features=["bar_levels"])
    assert not KEYS & set(rec), sorted(KEYS & set(rec))


test("absent for silence", _absent_for_silence)


print()
print(f"passed: {passed}  failed: {failed}")
if failed:
    for name, err in errors:
        print(f"  FAILED {name}: {err}")
    sys.exit(1)
