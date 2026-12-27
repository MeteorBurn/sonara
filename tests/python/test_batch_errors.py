#!/usr/bin/env python3
"""Test per-file error isolation in `sonara.analyze_batch`.

A single unreadable/undecodable file must never abort the batch. Every input
path must produce exactly one result entry, in input order, and failures must
carry a structured (`path`, `error`, `error_kind`) payload while valid files
still succeed.
"""

import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave

import sonara

passed = 0
failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}")


def write_sine_wav(path, freq=440.0, sr=22050, seconds=2.0):
    """Synthesize a mono 16-bit PCM WAV using the stdlib `wave` module."""
    n = int(sr * seconds)
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(32767 * 0.5 * math.sin(2 * math.pi * freq * i / sr))
            frames += struct.pack("<h", v)
        w.writeframes(bytes(frames))


# Far above the normal duration of a child, up to 5 s: only a hang reaches it.
CHILD_TIMEOUT = 60

CHILD_SETUP = """
import sys, threading
import numpy as np
import sonara

paths = [sys.argv[1]] * 512
# 30 s: stft uses the thread pool only from 32 frames.
signal = np.sin(np.arange(30 * 22050, dtype=np.float32) * 0.1)
done = []
"""

STFT_IN_ANOTHER_THREAD = CHILD_SETUP + """
started, stop = threading.Event(), threading.Event()
finished = []

def loop():
    while not stop.is_set():
        sonara.stft(signal)
        finished.append(1)
        started.set()

other = threading.Thread(target=loop, daemon=True)
other.start()
assert started.wait(30)
before = len(finished)
try:
    results = sonara.analyze_batch(paths, progress=lambda d, t: done.append(d))
finally:
    stop.set()
    other.join()
assert len(results) == len(done) == len(paths)
assert len(finished) > before
"""

STFT_INSIDE_PROGRESS = CHILD_SETUP + """
def progress(d, t):
    sonara.stft(signal)
    done.append(d)

results = sonara.analyze_batch(paths, progress=progress)
assert len(results) == len(done) == len(paths)
"""


FORGED_BESIDE_INTACT = """
import sys
import sonara

intact, forged = sys.argv[1:]
alone = sonara.analyze_batch([intact])
assert not alone[0].failed
results = sonara.analyze_batch([intact, forged])
assert len(results) == 2
assert results[0] == alone[0]
"""


def forge_flac_length(data):
    """Set the 36-bit total samples of STREAMINFO to the maximum, 2^36 - 1."""
    assert data[:4] == b"fLaC"
    data[21] |= 0x0F
    data[22:26] = b"\xff" * 4


def forge_mp3_length(data):
    """Set the frame count of the Xing/Info header to the maximum, 2^32 - 1."""
    tag = max(data.find(b"Xing"), data.find(b"Info"))
    assert tag >= 0 and data[tag + 7] & 1
    data[tag + 8:tag + 12] = b"\xff" * 4


def child_finishes(code, *args):
    """Run `code` in its own process: a hang or an abort cannot be handled from inside."""
    start = time.perf_counter()
    try:
        child = subprocess.run([sys.executable, "-c", code, *args],
                               capture_output=True, text=True, timeout=CHILD_TIMEOUT)
    except subprocess.TimeoutExpired:
        print(f"    child hung: no end after {CHILD_TIMEOUT} s")
        return False
    print(f"    child ended after {time.perf_counter() - start:.1f}s")
    if child.returncode != 0:
        print(f"    exit code {child.returncode}: {child.stderr}")
    return child.returncode == 0


def main():
    tmp = tempfile.mkdtemp(prefix="sonara_batch_")

    valid_wav = os.path.join(tmp, "valid.wav")
    write_sine_wav(valid_wav)

    missing = os.path.join(tmp, "does_not_exist.mp3")

    # A text file masquerading as an mp3 — probe must reject it.
    fake_mp3 = os.path.join(tmp, "not_audio.mp3")
    with open(fake_mp3, "w") as f:
        f.write("this is plain text, definitely not an audio bitstream\n" * 50)

    fixtures = os.path.join(os.path.dirname(__file__), "..", "fixtures")
    # Mid-stream frame damage → decode must skip the bad packets and succeed.
    corrupt_mp3 = os.path.join(fixtures, "corrupt.mp3")
    # Every packet damaged → decode recovery must NOT mask total failure.
    allbad_mp3 = os.path.join(fixtures, "allbad.mp3")

    paths = [valid_wav, missing, fake_mp3, corrupt_mp3, allbad_mp3]
    results = sonara.analyze_batch(paths, mode="compact")

    print("=" * 60)
    print("  analyze_batch per-file error isolation")
    print("=" * 60)

    # 1. One entry per input, in input order.
    check("one result per input path", len(results) == len(paths))

    valid_res, missing_res, fake_res, corrupt_res, allbad_res = results

    # 2. Valid file succeeded and carries real features (no error).
    check("valid file succeeded (no error key)", not valid_res.failed)
    check("valid file has bpm", "bpm" in valid_res)
    check("valid file has duration", valid_res.get("duration_sec", 0) > 1.5)
    check("valid file carries its input path", valid_res.get("path") == valid_wav)

    # 3. Missing file → structured 'io' failure, batch not aborted.
    check("missing file failed", missing_res.failed)
    check("missing file error_kind == io",
          missing_res.get("error_kind") == "io")
    check("missing file path preserved",
          missing_res.get("path") == missing)
    check("missing file error message non-empty",
          bool(missing_res.get("error")))

    # 4. Non-audio file → decode/unsupported failure (not io, not success).
    check("fake mp3 failed", fake_res.failed)
    check("fake mp3 error_kind is decode/unsupported",
          fake_res.get("error_kind") in ("decode", "unsupported_format"))
    check("fake mp3 error mentions the path",
          os.path.basename(fake_mp3) in fake_res.get("error", ""))

    # 5. Damaged-mid-stream mp3 → packet-level recovery, analysis succeeds.
    check("corrupt mp3 recovered (no error)", not corrupt_res.failed)
    check("corrupt mp3 duration ≈ 3s",
          2.5 <= corrupt_res.get("duration_sec", 0) <= 3.2)

    # 6. Every-packet-damaged mp3 → still a structured decode failure.
    check("all-bad mp3 failed", allbad_res.failed)
    check("all-bad mp3 error_kind == decode",
          allbad_res.get("error_kind") == "decode")
    check("all-bad mp3 error mentions the path",
          os.path.basename(allbad_mp3) in allbad_res.get("error", ""))

    print(f"\n  error_kinds: "
          f"{[r.get('error_kind') for r in results]}")

    # 7. Progress callback: fires once per file (completion order), reporting
    #    a monotonic `done` count and a constant `total == len(paths)`.
    calls = []
    prog_results = sonara.analyze_batch(
        paths, mode="compact",
        progress=lambda d, t: calls.append((d, t)),
    )
    check("progress called once per file", len(calls) == len(paths))
    check("progress total always == len(paths)",
          all(t == len(paths) for _, t in calls))
    check("progress done reports each completion exactly once",
          sorted(d for d, _ in calls) == list(range(1, len(paths) + 1)))
    check("progress calls arrive as (1, n) to (n, n) in order",
          calls == [(i, len(paths)) for i in range(1, len(paths) + 1)])
    check("progress run returns one entry per path", len(prog_results) == len(paths))
    check("progress run entries all carry 'path'",
          all(r.get("path") for r in prog_results))

    # 8. A raising callback must never abort the batch nor propagate.
    boom_calls = []

    def boom(d, t):
        boom_calls.append(d)
        raise ZeroDivisionError("callback intentionally broken")

    try:
        raising_results = sonara.analyze_batch(paths, mode="compact", progress=boom)
        check("raising callback does not propagate", True)
        check("raising callback still returns all entries",
              len(raising_results) == len(paths))
        check("raising callback is still called for every file", len(boom_calls) == len(paths))
    except Exception as e:  # noqa: BLE001
        check("raising callback does not propagate", False)
        print(f"    unexpected exception: {e!r}")

    # 9. A non-callable progress fails fast with TypeError.
    try:
        sonara.analyze_batch(paths, mode="compact", progress=42)
        check("non-callable progress raises TypeError", False)
    except TypeError:
        check("non-callable progress raises TypeError", True)
    except Exception as e:  # noqa: BLE001
        check("non-callable progress raises TypeError", False)
        print(f"    wrong exception type: {e!r}")

    # 10. pathlib.Path inputs are accepted; result paths stay str.
    path_results = sonara.analyze_batch(
        [pathlib.Path(corrupt_mp3), pathlib.Path(missing)], mode="compact"
    )
    check("Path batch entries echo str paths",
          [r.get("path") for r in path_results] == [corrupt_mp3, missing])
    check("Path batch keeps per-file isolation",
          not path_results[0].failed and path_results[1].get("error_kind") == "io")
    check("analyze_file accepts a Path",
          sonara.analyze_file(pathlib.Path(corrupt_mp3)).get("bpm")
          == sonara.analyze_file(corrupt_mp3).get("bpm"))

    # 11. Without progress the batch releases the GIL too: another Python thread
    #     keeps ticking in the middle of the call, not only around its edges.
    stamps = []
    stop = threading.Event()

    def tick():
        while not stop.is_set():
            stamps.append(time.perf_counter())
            time.sleep(0.001)

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        start = time.perf_counter()
        sonara.analyze_batch([corrupt_mp3] * 512, mode="compact")
        end = time.perf_counter()
    finally:
        stop.set()
        ticker.join()
    quarter = (end - start) / 4
    mid_ticks = [s for s in stamps if start + quarter < s < end - quarter]
    print(f"    batch {end - start:.3f}s, ticks in its middle half: {len(mid_ticks)}")
    check("analyze_batch without progress releases the GIL", len(mid_ticks) > 0)

    # 12. No deadlock with a function that holds the GIL while it waits for the pool.
    check("batch with progress finishes beside stft in another thread",
          child_finishes(STFT_IN_ANOTHER_THREAD, corrupt_mp3))
    check("batch finishes with stft inside progress",
          child_finishes(STFT_INSIDE_PROGRESS, corrupt_mp3))

    # 13. progress runs in the thread that called analyze_batch, main or not.
    def callback_threads():
        threads = []
        sonara.analyze_batch(paths, progress=lambda d, t: threads.append(threading.get_ident()))
        return threads

    check("progress runs in the calling main thread",
          callback_threads() == [threading.get_ident()] * len(paths))
    seen = {}

    def call_from_thread():
        seen["callback"] = callback_threads()
        seen["caller"] = threading.get_ident()

    caller = threading.Thread(target=call_from_thread)
    caller.start()
    caller.join()
    check("progress runs in the calling non-main thread",
          seen.get("callback") == [seen.get("caller")] * len(paths))

    # 14. No paths: no call and no entries.
    empty_calls = []
    empty = sonara.analyze_batch([], progress=lambda d, t: empty_calls.append((d, t)))
    check("empty batch returns [] without calling progress", empty == [] and empty_calls == [])

    # 15. An interruption inside progress is raised, and progress is not called again.
    interrupted_calls = []

    def interrupt(d, t):
        interrupted_calls.append(d)
        if len(interrupted_calls) == 2:
            raise KeyboardInterrupt

    try:
        sonara.analyze_batch(paths, progress=interrupt)
        check("KeyboardInterrupt in progress is raised by analyze_batch", False)
    except KeyboardInterrupt:
        check("KeyboardInterrupt in progress is raised by analyze_batch", True)
    check("progress is not called after an interruption", len(interrupted_calls) == 2)

    # 16. A header that claims more audio than memory holds must not end the process.
    for name, forge in (("tagged.flac", forge_flac_length), ("tagged.mp3", forge_mp3_length)):
        intact = os.path.join(fixtures, name)
        data = bytearray(pathlib.Path(intact).read_bytes())
        forge(data)
        forged = os.path.join(tmp, f"forged_{name}")
        pathlib.Path(forged).write_bytes(data)
        check(f"forged length in {name} leaves the batch intact",
              child_finishes(FORGED_BESIDE_INTACT, intact, forged))

    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed} PASSED, {failed} FAILED")
    print(f"{'='*60}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
