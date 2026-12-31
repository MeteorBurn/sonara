#!/usr/bin/env python3
"""Tests for the opt-in `repet_foreground` feature (`repet_foreground_ratio`)."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import wave

import numpy as np
import sonara

SR = 22050


def make_loop_and_lead(secs: int = 32) -> tuple[np.ndarray, np.ndarray]:
    loop_len = SR * 4
    t_l = np.arange(loop_len, dtype=np.float64) / SR
    one = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t_l)
        + 0.2 * np.sin(2.0 * np.pi * 329.63 * t_l)
        + 0.15 * np.sin(2.0 * np.pi * 440.0 * t_l)
    ).astype(np.float32)
    y_loop = np.tile(one, secs // 4)

    n = len(y_loop)
    t_all = np.arange(n, dtype=np.float64) / SR
    freqs = [523.25, 587.33, 659.25, 698.46, 783.99, 880.0, 987.77, 1046.5, 1174.7, 1318.5]
    lead = np.zeros(n, dtype=np.float32)
    for sec in range(secs):
        f = freqs[(sec * 7 + sec // 3) % len(freqs)] * (1.0 + 0.03 * (sec % 5))
        s0, s1 = sec * SR, min((sec + 1) * SR, n)
        lead[s0:s1] = np.sin(2.0 * np.pi * f * t_all[s0:s1]).astype(np.float32)
    scale = float(np.sqrt(np.mean(y_loop**2)) / max(np.sqrt(np.mean(lead**2)), 1e-9))
    lead *= scale
    return y_loop, lead


def test_modes_and_non_leakage() -> None:
    y_loop, lead = make_loop_and_lead(32)
    mix = y_loop + lead

    r_compact = sonara.analyze_signal(mix, sr=SR, mode="compact")
    assert "repet_foreground_ratio" not in r_compact

    r_playlist = sonara.analyze_signal(mix, sr=SR, mode="playlist")
    assert "repet_foreground_ratio" not in r_playlist

    r_full = sonara.analyze_signal(mix, sr=SR, mode="full")
    assert "repet_foreground_ratio" in r_full
    assert 0.0 <= r_full["repet_foreground_ratio"] <= 1.0

    r_alone = sonara.analyze_signal(mix, sr=SR, features=["repet_foreground"])
    assert r_alone["repet_foreground_ratio"] == r_full["repet_foreground_ratio"]
    assert "hpss_percussive_ratio" not in r_alone
    assert "bar_low_db" not in r_alone
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r_alone.print()
    assert "Foreground share" in buf.getvalue()


def test_physical_invariants_and_edges() -> None:
    y_loop, lead = make_loop_and_lead(32)

    r_loop = sonara.analyze_signal(y_loop, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"]
    assert r_loop <= 0.05, f"expected <= 0.05 on pure loop, got {r_loop}"

    # Monotonic lead-over-loop
    prev = -1.0
    for gain in (0.0, 0.25, 0.5, 1.0, 2.0):
        val = sonara.analyze_signal(y_loop + gain * lead, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"]
        assert val > prev, f"not monotonic at gain={gain}: prev={prev}, val={val}"
        prev = val

    # +-12 dB loudness invariance
    mix = y_loop + lead
    v0 = sonara.analyze_signal(mix, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"]
    v_hi = sonara.analyze_signal(mix * 4.0, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"]
    v_lo = sonara.analyze_signal(mix * 0.25, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"]
    assert abs(v0 - v_hi) < 1e-4 and abs(v0 - v_lo) < 1e-4

    # Mono and identical stereo input produce the exact same value
    stereo = np.stack([mix, mix], axis=0)
    v_stereo = sonara.analyze_signal(stereo, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"]
    assert v_stereo == v0, f"mono ({v0}) != identical stereo ({v_stereo})"

    # Stationary broadband noise reads near 0.0
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(SR * 20).astype(np.float32) * 0.1
    v_noise = sonara.analyze_signal(noise, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"]
    assert v_noise <= 0.05, f"expected <= 0.05 on stationary white noise, got {v_noise}"

    # Silence, constant DC, short file
    sil = np.zeros(SR * 20, dtype=np.float32)
    assert sonara.analyze_signal(sil, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"] == 0.0

    dc = np.full(SR * 20, 0.5, dtype=np.float32)
    assert sonara.analyze_signal(dc, sr=SR, features=["repet_foreground"])["repet_foreground_ratio"] == 0.0

    short = np.full(SR * 3, 0.1, dtype=np.float32)
    assert "repet_foreground_ratio" not in sonara.analyze_signal(short, sr=SR, features=["repet_foreground"])


def test_augment_and_roundtrip() -> None:
    y_loop, lead = make_loop_and_lead(32)
    mix = np.clip(y_loop + lead, -1.0, 1.0)
    pcm = (mix * 32767.0).astype("<i2")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(pcm.tobytes())

        base = sonara.analyze_file(wav_path, mode="compact")
        assert "repet_foreground_ratio" not in base

        aug = sonara.augment_analysis(base, ["repet_foreground"], audio_path=wav_path)
        direct = sonara.analyze_file(wav_path, features=["repet_foreground"])
        assert aug["repet_foreground_ratio"] == direct["repet_foreground_ratio"]

        # Round-trip already-populated record through augment_analysis (no-op)
        again = sonara.augment_analysis(aug, [])
        assert again["repet_foreground_ratio"] == aug["repet_foreground_ratio"]
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


if __name__ == "__main__":
    test_modes_and_non_leakage()
    test_physical_invariants_and_edges()
    test_augment_and_roundtrip()
    print("test_repet_foreground: OK")
