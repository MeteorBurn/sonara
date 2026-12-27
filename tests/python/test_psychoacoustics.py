"""Public API checks for Sonara's psychoacoustic measures."""

from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import sonara


REFERENCE_RATE = 22_050
VALUE_KEYS = ("sharpness", "roughness")

# Relative and absolute tolerance between routes. Sharpness (acum): DIN 45692, clause 6.
# Roughness (asper): the acceptance limit against the reference implementation.
TOLERANCE = {
    "sharpness": (0.05, 0.05), "roughness": (0.05, 0.01),
}

passed = 0


def test(name, fn):
    global passed
    fn()
    passed += 1
    print(f"  PASS  {name}")


def values_only():
    sr = REFERENCE_RATE
    time = np.arange(sr, dtype=np.float32) / sr
    signal = (0.3 * np.sin(2 * np.pi * 220 * time) + 0.2 * np.sin(2 * np.pi * 660 * time)).astype(np.float32)
    fused = sonara.analyze_signal(signal, sr=sr, features=["psychoacoustics"])
    # Acum and asper have no upper limit.
    for key in VALUE_KEYS:
        assert 0.0 <= fused[key] < float("inf"), key
    assert "embedding" not in fused and "embedding_version" not in fused
    for dependency in (
        "mfcc_mean", "chroma_mean", "spectral_contrast_mean",
        "key", "dissonance", "chord_sequence",
    ):
        assert dependency not in fused, dependency


def _fixture():
    sr = REFERENCE_RATE
    time = np.arange(sr * 10, dtype=np.float32) / sr
    carrier = np.sin(2 * np.pi * 180 * time)
    edge = np.sign(np.sin(2 * np.pi * 2_900 * time))
    pulse = np.where(
        (time * 5.0) % 1.0 < 0.12,
        np.sin(2 * np.pi * 900 * time),
        0.0,
    )
    signal = 0.28 * carrier + 0.08 * edge + 0.22 * pulse
    # Nothing in the resamplers' transition band below 11 025 Hz: every rate holds one signal.
    spectrum = np.fft.rfft(signal)
    spectrum[np.fft.rfftfreq(len(signal), 1 / sr) > 10_000] = 0
    return np.fft.irfft(spectrum, len(signal)).astype(np.float32)


def _upsample(signal, source_rate, target_rate):
    """Band-limited: interpolating between samples would add images the sharpness hears."""
    length = round(len(signal) * target_rate / source_rate)
    spectrum = np.fft.rfft(signal)
    return (np.fft.irfft(spectrum, length) * (length / len(signal))).astype(np.float32)


def cross_rate_routes():
    fixture = _fixture()
    reference = sonara.analyze_signal(fixture, sr=REFERENCE_RATE, features=["psychoacoustics"])
    for sr in (32_000, 44_100, 48_000):
        signal = _upsample(fixture, REFERENCE_RATE, sr)
        fused = sonara.analyze_signal(signal, sr=sr, features=["psychoacoustics"])
        for key in VALUE_KEYS:
            relative, absolute = TOLERANCE[key]
            limit = max(relative * reference[key], absolute)
            assert abs(fused[key] - reference[key]) <= limit, (sr, key, fused[key], reference[key])
        assert fused["provenance"]["sample_rate"] == sr

    sr = 48_000
    signal = _upsample(fixture, REFERENCE_RATE, sr)
    generic = sonara.analyze_signal(signal, sr=sr, features=["rms"])
    fused = sonara.analyze_signal(signal, sr=sr, features=["rms", "psychoacoustics"])
    for key in ("bpm", "beats", "rms_mean", "spectral_centroid_mean"):
        assert fused[key] == generic[key], key
    assert fused["provenance"]["requested_features"] == ["psychoacoustics", "rms"]

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fixture-48k.wav"
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sr)
            output.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
        file_reference = sonara.analyze_file(
            str(path), sr=REFERENCE_RATE, features=["psychoacoustics"]
        )
        for requested_rate in (0, 32_000, 44_100, 48_000):
            file_result = sonara.analyze_file(
                str(path), sr=requested_rate, features=["psychoacoustics"]
            )
            for key in VALUE_KEYS:
                assert file_result[key] == file_reference[key], (requested_rate, key)


test("two values, no dependency leakage", values_only)
test("cross-rate signal and file routes", cross_rate_routes)

print(f"\n{passed} psychoacoustics API checks passed")
