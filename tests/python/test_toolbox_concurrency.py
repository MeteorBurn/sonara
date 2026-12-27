#!/usr/bin/env python3
"""Test GIL release and thread-safety of heavy Python toolbox bindings.

Verifies:
(a) Another Python thread makes progress while heavy toolbox calls execute.
(b) Running `stft` and `spectral_centroid` concurrently with
    `analyze_batch(progress=...)` completes without stalling Python threads.
(c) Concurrent detached calls on shared immutable NumPy arrays return
    values identical to single-threaded calls.
(d) Detached array-taking bindings document the non-mutation contract.
"""

import math
import os
import struct
import sys
import tempfile
import threading
import time
import wave

import numpy as np
import sonara

passed = 0
failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        extra = f" ({detail})" if detail else ""
        print(f"  FAIL  {name}{extra}")


def write_sine_wav(path, freq=440.0, sr=22050, seconds=2.0):
    n = int(sr * seconds)
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(32767 * 0.5 * math.sin(2.0 * math.pi * freq * i / sr))
            frames += struct.pack("<h", v)
        w.writeframes(bytes(frames))


def measure_python_progress_during(fn):
    """Run `fn()` in the calling thread while another Python thread counts ticks.

    Because CPython never switches threads inside an extension call that holds
    the GIL, `ticks_during == 0` if the GIL is held throughout `fn()`.
    """
    ready = threading.Event()
    stop = threading.Event()
    ticks = 0

    def counter():
        nonlocal ticks
        ready.set()
        while not stop.is_set():
            ticks += 1

    t = threading.Thread(target=counter, daemon=True)
    t.start()
    ready.wait(5.0)
    # Give the counter thread a moment to enter its loop.
    time.sleep(0.005)
    before = ticks
    fn()
    after = ticks
    stop.set()
    t.join(timeout=5.0)
    return after - before


def main():
    sr = 22050
    t_long = np.arange(sr * 120, dtype=np.float32) / sr
    y_long = (0.4 * np.sin(2.0 * np.pi * 220.0 * t_long)
              + 0.2 * np.sin(2.0 * np.pi * 660.0 * t_long)).astype(np.float32)
    y_10s = y_long[: sr * 10].copy()
    y_30s = y_long[: sr * 30].copy()
    y_3s = y_long[: sr * 3].copy()

    D_long = sonara.stft(y_long)
    D_10s = sonara.stft(y_10s)
    S_10s, _ = sonara.magphase(D_10s)
    P_long = np.abs(D_long) ** 2
    freqs = sonara.fft_frequencies(sr=float(sr), n_fft=2048)

    print("=== (a) Another Python thread progresses during heavy toolbox calls ===")
    heavy_calls = [
        ("stft (120s)", lambda: sonara.stft(y_long)),
        ("istft (120s)", lambda: sonara.istft(D_long)),
        ("griffinlim (10s, 10 iter)", lambda: sonara.griffinlim(S_10s, n_iter=10)),
        ("cqt (30s)", lambda: sonara.cqt(y_30s, sr=sr)),
        ("pyin (10s)", lambda: sonara.pyin(y_10s, fmin=65.0, fmax=2000.0, sr=sr)),
        ("melspectrogram (120s)", lambda: sonara.melspectrogram(y=y_long, sr=float(sr))),
        ("resample (120s, 44.1k->48k)", lambda: sonara.resample(y_long, orig_sr=44100, target_sr=48000)),
        ("onset_strength_method complex (120s)", lambda: sonara.onset_strength_method(y_long, sr=sr, method="complex")),
        ("hpcp (120s)", lambda: sonara.hpcp(P_long, freqs)),
        ("effects.melody_separate (10s)", lambda: sonara.effects.melody_separate(y_10s, sr=sr)),
    ]
    for label, fn in heavy_calls:
        delta = measure_python_progress_during(fn)
        check(f"GIL released during {label}", delta > 0, f"ticks={delta}")

    print("\n=== (b) stft & spectral_centroid alongside analyze_batch(progress=...) ===")
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "tone.wav")
        write_sine_wav(wav_path, seconds=2.0)
        paths = [wav_path] * 64

        stop = threading.Event()
        stft_count = 0
        centroid_count = 0
        hb_ticks = 0
        errors = []

        def run_stft():
            nonlocal stft_count
            try:
                while not stop.is_set():
                    sonara.stft(y_30s)
                    stft_count += 1
            except BaseException as exc:
                errors.append(("stft", exc))

        def run_centroid():
            nonlocal centroid_count
            try:
                while not stop.is_set():
                    sonara.spectral_centroid(y=y_30s, sr=float(sr))
                    centroid_count += 1
            except BaseException as exc:
                errors.append(("spectral_centroid", exc))

        def heartbeat():
            nonlocal hb_ticks
            while not stop.is_set():
                hb_ticks += 1
                time.sleep(0.002)

        threads = [
            threading.Thread(target=run_stft, daemon=True),
            threading.Thread(target=run_centroid, daemon=True),
            threading.Thread(target=heartbeat, daemon=True),
        ]
        for th in threads:
            th.start()

        progress_calls = []
        t0 = time.perf_counter()
        try:
            results = sonara.analyze_batch(
                paths,
                mode="compact",
                progress=lambda done, total: progress_calls.append((done, total)),
            )
        finally:
            stop.set()
            for th in threads:
                th.join(timeout=10.0)
        elapsed = time.perf_counter() - t0

        check("no worker exceptions", len(errors) == 0, str(errors))
        check("all 64 batch items succeeded", len(results) == 64 and all(not r.failed for r in results))
        check("all 64 progress callbacks ran", len(progress_calls) == 64 and progress_calls[-1] == (64, 64))
        check("stft thread ran alongside batch", stft_count > 0, f"stft_count={stft_count}")
        check("spectral_centroid thread ran alongside batch", centroid_count > 0, f"centroid_count={centroid_count}")
        check("heartbeat Python thread progressed", hb_ticks > 0, f"hb_ticks={hb_ticks}, elapsed={elapsed:.2f}s")

    print("\n=== (c) Concurrent detached calls match single-threaded results ===")
    D_3s = sonara.stft(y_3s)
    P_3s = np.abs(D_3s) ** 2
    CQ_3s = sonara.cqt(y_3s, sr=sr, n_bins=36)

    y_3s.setflags(write=False)
    D_3s.setflags(write=False)
    P_3s.setflags(write=False)
    CQ_3s.setflags(write=False)
    freqs.setflags(write=False)

    cases = [
        ("stft", lambda: sonara.stft(y_3s)),
        ("istft", lambda: sonara.istft(D_3s)),
        ("phase_vocoder", lambda: sonara.phase_vocoder(D_3s, rate=1.25)),
        ("cqt", lambda: sonara.cqt(y_3s, sr=sr, n_bins=36)),
        ("icqt", lambda: sonara.icqt(CQ_3s, sr=sr)),
        ("yin", lambda: sonara.yin(y_3s, fmin=65.0, fmax=2000.0, sr=sr)),
        ("pyin", lambda: sonara.pyin(y_3s, fmin=65.0, fmax=2000.0, sr=sr)),
        ("estimate_tuning", lambda: sonara.estimate_tuning(y=y_3s, sr=sr)),
        ("melspectrogram", lambda: sonara.melspectrogram(y=y_3s, sr=float(sr))),
        ("mfcc", lambda: sonara.mfcc(y=y_3s, sr=float(sr))),
        ("chroma_stft", lambda: sonara.chroma_stft(y=y_3s, sr=float(sr))),
        ("spectral_centroid", lambda: sonara.spectral_centroid(y=y_3s, sr=float(sr))),
        ("onset_strength", lambda: sonara.onset_strength(y_3s, sr=sr)),
        ("onset_strength_method", lambda: sonara.onset_strength_method(y_3s, sr=sr, method="complex")),
        ("hpcp", lambda: sonara.hpcp(P_3s, freqs)),
        ("dissonance", lambda: sonara.dissonance(P_3s, freqs)),
        ("resample", lambda: sonara.resample(y_3s, orig_sr=sr, target_sr=16000)),
        ("beat_track", lambda: sonara.beat_track(y=y_3s, sr=sr)),
        ("metrogram", lambda: sonara.feature.metrogram(y=y_3s, sr=sr, win_length=64)),
        ("tempo", lambda: sonara.feature.tempo(y=y_3s, sr=sr)),
        ("melody_separate", lambda: sonara.effects.melody_separate(y_3s, sr=sr)),
    ]

    refs = {name: fn() for name, fn in cases}

    def equal(a, b):
        if isinstance(a, tuple):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray):
            return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)
        if isinstance(a, float) and math.isnan(a) and math.isnan(b):
            return True
        return a == b

    barrier = threading.Barrier(4)
    mismatches = []

    def worker():
        barrier.wait()
        for name, fn in cases:
            got = fn()
            if not equal(got, refs[name]):
                mismatches.append(name)

    workers = [threading.Thread(target=worker) for _ in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(timeout=60.0)

    check("4-thread concurrent results match single-threaded", len(mismatches) == 0, str(mismatches))

    print("\n=== (d) Borrowed NumPy input non-mutation contract documented ===")
    documented_fns = [
        sonara.stft,
        sonara.istft,
        sonara.cqt,
        sonara.pyin,
        sonara.melspectrogram,
        sonara.spectral_centroid,
        sonara.resample,
        sonara.hpcp,
        sonara.effects.melody_separate,
    ]
    missing_docs = [
        f.__name__
        for f in documented_fns
        if "Do not modify" not in (f.__doc__ or "") or "GIL" not in (f.__doc__ or "")
    ]
    check("detached bindings document GIL release & non-mutation", len(missing_docs) == 0, str(missing_docs))

    print("=" * 70)
    print(f"  RESULTS: {passed} PASSED, {failed} FAILED out of {passed + failed} tests")
    print("=" * 70)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
