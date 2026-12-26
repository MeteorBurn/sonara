#!/usr/bin/env python3
"""Tests for the opt-in named sections.

Structure is opt-in: it must be ABSENT from every default mode and PRESENT only
when requested via features=["structure"].
"""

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


sr = 22050
STRUCTURE_KEYS = [
    "segments",
    "intro_end_sec",
    "outro_start_sec",
]


# (bars, kick and bass in full force): one bar of four beats at 128 BPM lasts 1.875 s.
FORM = [(8, False), (16, True), (8, False), (16, True), (8, False)]
NAMES = ["intro", "drop", "breakdown", "drop", "outro"]
BEAT = 60.0 / 128.0


def _club_track():
    """A tick on every beat; in full force a kick and a chord, otherwise another chord."""
    full = np.repeat([f for _, f in FORM], [bars for bars, _ in FORM])
    t = np.arange(int(len(full) * 4 * BEAT * sr)) / sr
    since_beat = t % BEAT

    def tone(hz):
        return np.sin(2 * np.pi * hz * t)

    kick = np.sin(2 * np.pi * 55.0 * since_beat) * np.exp(-since_beat / 0.045)
    loud = 0.7 * kick + 0.05 * (tone(440.0) + tone(554.0) + tone(659.0))
    quiet = 0.05 * (tone(294.0) + tone(1175.0))
    in_force = full[np.minimum((t / (4 * BEAT)).astype(int), len(full) - 1)]
    tick = 0.15 * tone(2000.0) * np.exp(-since_beat / 0.01)
    return (tick + np.where(in_force, loud, quiet)).astype(np.float32)


y_struct = _club_track()
duration = len(y_struct) / sr

print("=" * 70)
print("  Testing sonara structure (opt-in)")
print("=" * 70)

# ---- Opt-in / absence ----
print("\n--- Absent in compact/playlist, present in full ---")

r = sonara.analyze_signal(y_struct[: 15 * sr], sr=sr, mode="full")
test("structure present in full mode",
     lambda r=r: None if "segments" in r
     else (_ for _ in ()).throw(AssertionError("segments missing in full")))

for mode in ("compact", "playlist"):
    r = sonara.analyze_signal(y_struct[: 15 * sr], sr=sr, mode=mode)
    test(f"structure absent in {mode} mode",
         lambda r=r, mode=mode: (
             None if all(k not in r for k in STRUCTURE_KEYS)
             else (_ for _ in ()).throw(AssertionError(f"structure keys leaked into {mode}"))
         ))

# ---- Present when requested ----
print("\n--- Present with features=['structure'] ---")

r = sonara.analyze_signal(y_struct, sr=sr, features=["structure"])

test("all structure keys present",
     lambda: None if all(k in r for k in STRUCTURE_KEYS)
     else (_ for _ in ()).throw(AssertionError(f"missing: {[k for k in STRUCTURE_KEYS if k not in r]}")))

# ---- Segment invariants ----
print("\n--- Segment invariants ---")

segs = r["segments"]

test("segments is a list of dicts with the right keys",
     lambda: None if (isinstance(segs, list) and len(segs) >= 1
                      and all(set(s) == {"start_sec", "end_sec", "name"} for s in segs))
     else (_ for _ in ()).throw(AssertionError("bad segment dicts")))

test("names are the four sections or None, never the same twice in a row",
     lambda: None if all(s["name"] in ("intro", "drop", "breakdown", "outro", None) for s in segs)
     and all(a["name"] != b["name"] for a, b in zip(segs, segs[1:]))
     else (_ for _ in ()).throw(AssertionError(f"{[s['name'] for s in segs]}")))

test("first segment starts at ~0",
     lambda: None if abs(segs[0]["start_sec"]) < 0.5
     else (_ for _ in ()).throw(AssertionError(f"first start={segs[0]['start_sec']}")))

test("last segment ends at ~duration",
     lambda: None if abs(segs[-1]["end_sec"] - duration) < 1.0
     else (_ for _ in ()).throw(AssertionError(f"last end={segs[-1]['end_sec']} vs {duration}")))

test("segments ordered, non-overlapping, contiguous",
     lambda: None if all(
         segs[i]["end_sec"] > segs[i]["start_sec"]
         and abs(segs[i]["end_sec"] - segs[i + 1]["start_sec"]) < 0.05
         for i in range(len(segs) - 1)
     ) and segs[-1]["end_sec"] > segs[-1]["start_sec"]
     else (_ for _ in ()).throw(AssertionError("segments not contiguous/ordered")))

# ---- Known structure recovered ----
print("\n--- Known structure recovered ---")

test("the sections carry their names",
     lambda: None if [s["name"] for s in segs] == NAMES
     else (_ for _ in ()).throw(AssertionError(f"{segs}")))

truth = np.cumsum([bars for bars, _ in FORM])[:-1] * 4 * BEAT

test("the edges lie on the bar lines",
     lambda: None if np.allclose([s["end_sec"] for s in segs[:-1]], truth, rtol=0, atol=0.1)
     else (_ for _ in ()).throw(AssertionError(f"{[s['end_sec'] for s in segs]} vs {truth}")))

test("intro_end is the end of the intro, outro_start the start of the outro",
     lambda: None if r["intro_end_sec"] == segs[0]["end_sec"]
     and r["outro_start_sec"] == segs[-1]["start_sec"]
     else (_ for _ in ()).throw(AssertionError(f"{r['intro_end_sec']}, {r['outro_start_sec']}")))

silent = sonara.analyze_signal(np.zeros(40 * sr, dtype=np.float32), sr=sr, features=["structure"])

test("silence is one segment without a name",
     lambda: None if [s["name"] for s in silent["segments"]] == [None]
     and silent["intro_end_sec"] == 0.0 and silent["outro_start_sec"] == silent["duration_sec"]
     else (_ for _ in ()).throw(AssertionError(f"{silent['segments']}")))

test(".print() runs without error",
     lambda: r.print())

# ---- Summary ----
print(f"\n{'=' * 70}")
print(f"  RESULTS: {passed} PASSED, {failed} FAILED out of {passed + failed} tests")
print(f"{'=' * 70}")
if errors:
    print("\nFailed tests:")
    for name, err in errors:
        print(f"  - {name}: {err}")

sys.exit(1 if failed > 0 else 0)
