#!/usr/bin/env python3
"""Tests for the opt-in beat-grid feature.

Verifies that:
  - the beat-grid keys are ABSENT in the default modes (opt-in),
  - they are PRESENT when requested via features=["beatgrid"],
  - downbeats are a subset of beats, roughly one per bar,
  - grid_offset_sec is non-negative and grid_stability is in [0, 1].
"""

import sys
import numpy as np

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


import sonara

# ============================================================
# Synthetic kick-accented 4/4 click train (120 BPM)
# ============================================================
sr = 22050
dur_s = 8
bpm = 120.0
interval = int(round(60.0 / bpm * sr))  # samples per beat
y = np.zeros(dur_s * sr, dtype=np.float32)
beat_idx = 0
pos = 0
while pos < len(y):
    # Loud kick (low sine) on beat 1 of each bar, quieter click elsewhere.
    if beat_idx % 4 == 0:
        amp, freq = 1.0, 80.0
    else:
        amp, freq = 0.3, 1500.0
    n = min(200, len(y) - pos)
    y[pos:pos + n] += (amp * np.sin(2 * np.pi * freq * np.arange(n) / sr)).astype(np.float32)
    pos += interval
    beat_idx += 1

GRID_KEYS = ("beat_times_sec", "grid_offset_sec", "downbeats", "four_bar_starts", "grid_stability")

print("=" * 70)
print("  Testing sonara beat grid (opt-in)")
print("=" * 70)

# ============================================================
# Opt-in: absent in compact and playlist, present in full
# ============================================================
print("\n--- compact/playlist must NOT contain beat-grid keys ---")

r = sonara.analyze_signal(y, sr=sr, mode="full")
test(
    "full: beat-grid keys present",
    lambda r=r: (
        None
        if all(k in r for k in GRID_KEYS)
        else (_ for _ in ()).throw(AssertionError(
            f"missing keys: {[k for k in GRID_KEYS if k not in r]}"))
    ),
)

for mode in ("compact", "playlist"):
    r = sonara.analyze_signal(y, sr=sr, mode=mode)
    test(
        f"{mode}: no beat-grid keys",
        lambda r=r: (
            None
            if all(k not in r for k in GRID_KEYS)
            else (_ for _ in ()).throw(AssertionError(
                f"unexpected keys: {[k for k in GRID_KEYS if k in r]}"))
        ),
    )

# ============================================================
# Present when requested
# ============================================================
print("\n--- features=['beatgrid'] populates the keys ---")

r = sonara.analyze_signal(y, sr=sr, mode="playlist", features=["beatgrid"])

for k in GRID_KEYS:
    test(f"key present: {k}", lambda k=k: (
        None if k in r else (_ for _ in ()).throw(AssertionError(f"{k} missing"))
    ))

# Also works without a mode (pure feature request).
r_compact = sonara.analyze_signal(y, sr=sr, features=["beatgrid"])
test("feature-only request populates keys",
     lambda: (None if all(k in r_compact for k in GRID_KEYS)
              else (_ for _ in ()).throw(AssertionError("keys missing for feature-only request"))))

# ============================================================
# Value / relationship checks
# ============================================================
print("\n--- Value checks ---")

beats = r["beats"]
downbeats = r["downbeats"]

test("grid_offset_sec >= 0",
     lambda: (None if r["grid_offset_sec"] >= 0.0
              else (_ for _ in ()).throw(AssertionError(f"offset {r['grid_offset_sec']} < 0"))))

test("grid_stability in [0, 1]",
     lambda: (None if 0.0 <= r["grid_stability"] <= 1.0
              else (_ for _ in ()).throw(AssertionError(f"stability {r['grid_stability']} out of range"))))

test("regular click train has high stability",
     lambda: (None if r["grid_stability"] > 0.8
              else (_ for _ in ()).throw(AssertionError(f"stability {r['grid_stability']} too low for a steady grid"))))

test("beat_times_sec are the beats before rounding to frames",
     lambda: (None if [round(t * sr / 512) for t in r["beat_times_sec"]] == beats
              else (_ for _ in ()).throw(AssertionError("times do not round to the beats"))))

test("downbeats are a subset of beats",
     lambda: (None if set(downbeats).issubset(set(beats))
              else (_ for _ in ()).throw(AssertionError("downbeats not a subset of beats"))))

# This signal has fewer than 8 bars of beats: the kick chose the bars.
test("four_bar_starts abstains with too few beats",
     lambda: (None if r["four_bar_starts"] is None
              else (_ for _ in ()).throw(AssertionError(f"got {r['four_bar_starts']}"))))

test("downbeats non-empty",
     lambda: (None if len(downbeats) > 0
              else (_ for _ in ()).throw(AssertionError("no downbeats found"))))


def _check_downbeat_count():
    expected = len(beats) / 4.0
    # ~one downbeat per bar; allow generous tolerance for edge bars.
    if abs(len(downbeats) - expected) > max(1.0, 0.5 * expected):
        raise AssertionError(
            f"len(downbeats)={len(downbeats)} not ~ len(beats)/4={expected:.1f}")


test("len(downbeats) ~= len(beats)/4", _check_downbeat_count)

# ============================================================
# Grids of another algorithm
# ============================================================
print("\n--- grid_mode ---")


def _check_grid_modes():
    own = sonara.analyze_signal(y, sr=sr, features=["beatgrid"])
    assert own["provenance"]["grid_mode"] == "sonara"
    # 24 s give every analyser something to work on.
    long = np.tile(y, 3)
    assert sonara.GRID_MODES[0] == "sonara" and "high_precision" in sonara.GRID_MODES
    for mode in sonara.GRID_MODES[1:]:
        r = sonara.analyze_signal(long, sr=sr, features=["beatgrid"], grid_mode=mode)
        assert r["provenance"]["grid_mode"] == mode
        assert abs(r["bpm"] - bpm) < 1.5, f"{mode}: {r['bpm']} BPM"
        assert len(r["beat_times_sec"]) == len(r["beats"]) > 40, mode


def _check_unknown_grid_mode():
    for analyze in (lambda **kw: sonara.analyze_signal(y, sr=sr, **kw),
                    lambda **kw: sonara.analyze_batch([], **kw)):
        try:
            analyze(grid_mode="rekordbox")
        except ValueError as error:
            assert "high_precision" in str(error)
        else:
            raise AssertionError("an unknown grid mode was accepted")


def _check_stored_grid_mode():
    record = dict(sonara.analyze_signal(y, sr=sr, features=["beatgrid"], grid_mode="normal"))
    again = sonara.augment_analysis(record, ["onset_density"])
    assert again["provenance"]["grid_mode"] == "normal"
    assert again["beat_times_sec"] == record["beat_times_sec"]
    # A record from before the setting is SONARA's own.
    record["provenance"] = {k: v for k, v in record["provenance"].items() if k != "grid_mode"}
    assert sonara.augment_analysis(record, [])["provenance"]["grid_mode"] == "sonara"


test("every grid mode finds the beats", _check_grid_modes)
test("an unknown grid mode raises ValueError", _check_unknown_grid_mode)
test("a stored record keeps its grid mode", _check_stored_grid_mode)

# ============================================================
# Summary
# ============================================================
print(f"\n{'='*70}")
print(f"  RESULTS: {passed} PASSED, {failed} FAILED out of {passed + failed} tests")
print(f"{'='*70}")

if errors:
    print("\nFailed tests:")
    for name, err in errors:
        print(f"  - {name}: {err}")

sys.exit(1 if failed > 0 else 0)
