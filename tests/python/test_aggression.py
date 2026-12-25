"""Public API checks for Sonara's aggression components."""

from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import sonara


# The rate forcefulness and rhythm are measured at.
CANONICAL_RATE = 22_050
COMPONENT_KEYS = (
    "aggression_forcefulness", "aggression_harshness",
    "aggression_tension", "aggression_rhythm",
)

# Relative and absolute tolerance between routes. Harshness (acum): DIN 45692, clause 6.
# Tension (asper): the acceptance limit against the reference implementation.
TOLERANCE = {
    "aggression_forcefulness": (0.0, 0.03), "aggression_harshness": (0.05, 0.05),
    "aggression_tension": (0.05, 0.01), "aggression_rhythm": (0.0, 0.03),
}

passed = 0


def test(name, fn):
    global passed
    fn()
    passed += 1
    print(f"  PASS  {name}")


def components_only():
    sr = CANONICAL_RATE
    time = np.arange(sr, dtype=np.float32) / sr
    signal = (0.3 * np.sin(2 * np.pi * 220 * time) + 0.2 * np.sin(2 * np.pi * 660 * time)).astype(np.float32)
    fused = sonara.analyze_signal(signal, sr=sr, features=["aggression"])
    for key in ("aggression_forcefulness", "aggression_rhythm"):
        assert 0.0 <= fused[key] <= 1.0, key
    # Acum and asper have no upper limit.
    for key in ("aggression_harshness", "aggression_tension"):
        assert 0.0 <= fused[key] < float("inf"), key
    assert "aggression_score" not in fused
    assert "aggression_confidence" not in fused
    assert "aggression_model_id" not in fused["provenance"]
    assert "embedding" not in fused and "embedding_version" not in fused
    for dependency in (
        "mfcc_mean", "chroma_mean", "spectral_contrast_mean", "energy",
        "danceability", "key", "valence", "dissonance", "chord_sequence",
    ):
        assert dependency not in fused, dependency


def _canonical_fixture():
    sr = CANONICAL_RATE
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
    canonical = _canonical_fixture()
    reference = sonara.analyze_signal(canonical, sr=CANONICAL_RATE, features=["aggression"])
    for sr in (32_000, 44_100, 48_000):
        signal = _upsample(canonical, CANONICAL_RATE, sr)
        fused = sonara.analyze_signal(signal, sr=sr, features=["aggression"])
        for key in COMPONENT_KEYS:
            relative, absolute = TOLERANCE[key]
            limit = max(relative * reference[key], absolute)
            assert abs(fused[key] - reference[key]) <= limit, (sr, key, fused[key], reference[key])
        assert fused["provenance"]["sample_rate"] == sr

    sr = 48_000
    signal = _upsample(canonical, CANONICAL_RATE, sr)
    generic = sonara.analyze_signal(signal, sr=sr, features=["rms"])
    fused = sonara.analyze_signal(signal, sr=sr, features=["rms", "aggression"])
    for key in ("bpm", "beats", "rms_mean", "spectral_centroid_mean"):
        assert fused[key] == generic[key], key
    assert fused["provenance"]["requested_features"] == ["aggression", "rms"]

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fixture-48k.wav"
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sr)
            output.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
        file_reference = sonara.analyze_file(
            str(path), sr=CANONICAL_RATE, features=["aggression"]
        )
        for requested_rate in (0, 32_000, 44_100, 48_000):
            file_result = sonara.analyze_file(
                str(path), sr=requested_rate, features=["aggression"]
            )
            for key in COMPONENT_KEYS:
                assert file_result[key] == file_reference[key], (requested_rate, key)


test("four components, no score, no dependency leakage", components_only)
test("cross-rate signal and file routes", cross_rate_routes)

print(f"\n{passed} aggression API checks passed")
