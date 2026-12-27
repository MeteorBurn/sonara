#!/usr/bin/env python3
"""Augment lane: dict ingestion round-trip, decode-free recompute equality,
blockers, the feature-dependency map, provenance bpm range, and the
empty request.

Uses the test(name, fn) harness. All
records come from synthetic signals; the audio-fallback test writes a
temporary WAV with the stdlib wave module.
"""

import copy
import os
import sys
import tempfile
import wave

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
print("  Testing sonara augment lane")
print("=" * 70)

SR = 22050
DUR = 5.0
_t = np.arange(int(SR * DUR)) / SR
# A tonal signal with a beat-like amplitude pattern so key/tempo paths engage.
_y = (
    0.5 * np.sin(2 * np.pi * 220.0 * _t)
    + 0.3 * np.sin(2 * np.pi * 277.18 * _t)
    + 0.2 * np.sin(2 * np.pi * 329.63 * _t)
).astype(np.float32)
_y *= (0.55 + 0.45 * np.sign(np.sin(2 * np.pi * 2.0 * _t))).astype(np.float32)

REC_PLAYLIST = sonara.analyze_signal(_y, sr=SR, mode="playlist")
REC_COMPACT = sonara.analyze_signal(_y, sr=SR, mode="compact")


# ------------------------------------------------------------
# Round trip: dict → struct → dict (augment with no request is a clone)
# ------------------------------------------------------------
def _roundtrip_playlist():
    aug = sonara.augment_analysis(REC_PLAYLIST, [])
    assert isinstance(aug, sonara.TrackAnalysis)
    assert aug == REC_PLAYLIST, "empty augment must round-trip the record exactly"
    assert aug is not REC_PLAYLIST


test("empty augment round-trips a playlist record exactly", _roundtrip_playlist)

FRAME_STATS_COMPACT = {
    "rms_std", "rms_delta_mean", "rms_iqr", "rms_p10", "rms_p90",
    "zero_crossing_rate_std",
    "spectral_centroid_std", "spectral_centroid_delta_mean", "spectral_centroid_iqr",
}
FRAME_STATS_PLAYLIST = {
    "spectral_bandwidth_std", "spectral_bandwidth_delta_mean",
    "spectral_rolloff_std", "spectral_rolloff_p10", "spectral_rolloff_p90",
    "spectral_flatness_std", "spectral_flatness_iqr",
    "spectral_flatness_p10", "spectral_flatness_p90",
}
FRAME_STATS_VECTORS = {
    "spectral_contrast_std": 7, "mfcc_std": 13, "mfcc_delta_mean": 13,
    "chroma_std": 12, "chroma_delta_mean": 12,
}


def _frame_stats_keys():
    every = FRAME_STATS_COMPACT | FRAME_STATS_PLAYLIST | set(FRAME_STATS_VECTORS)
    assert every <= set(REC_PLAYLIST), sorted(every - set(REC_PLAYLIST))
    for key, n in FRAME_STATS_VECTORS.items():
        assert len(REC_PLAYLIST[key]) == n, key
    present = every & set(REC_COMPACT)
    assert present == FRAME_STATS_COMPACT, sorted(present ^ FRAME_STATS_COMPACT)


test("frame statistics ship with their base features", _frame_stats_keys)

SPECTRAL_SHAPE = {
    "spectral_skewness_mean", "spectral_kurtosis_excess_mean",
    "spectral_slope_db_per_octave_mean", "spectral_decrease_mean",
}


def _spectral_shape_keys():
    assert SPECTRAL_SHAPE <= set(REC_PLAYLIST), sorted(SPECTRAL_SHAPE - set(REC_PLAYLIST))
    assert not SPECTRAL_SHAPE & set(REC_COMPACT), sorted(SPECTRAL_SHAPE & set(REC_COMPACT))
    only = sonara.analyze_signal(_y, sr=SR, features=["spectral_shape"])
    assert {k: only[k] for k in SPECTRAL_SHAPE} == {k: REC_PLAYLIST[k] for k in SPECTRAL_SHAPE}


test("spectral_shape ships in playlist mode and on request", _spectral_shape_keys)

SPECTRAL_TEXTURE = {
    "spectral_flux_mean", "spectral_flux_std", "spectral_crest_mean",
    "spectral_entropy_mean", "spectral_irregularity_mean",
}


def _spectral_texture_keys():
    assert SPECTRAL_TEXTURE <= set(REC_PLAYLIST), sorted(SPECTRAL_TEXTURE - set(REC_PLAYLIST))
    assert not SPECTRAL_TEXTURE & set(REC_COMPACT), sorted(SPECTRAL_TEXTURE & set(REC_COMPACT))
    only = sonara.analyze_signal(_y, sr=SR, features=["spectral_texture"])
    assert {k: only[k] for k in SPECTRAL_TEXTURE} == {k: REC_PLAYLIST[k] for k in SPECTRAL_TEXTURE}


test("spectral_texture ships in playlist mode and on request", _spectral_texture_keys)

MEL_BANDS = {"mel_bands_mean", "mel_bands_std", "mel_bands_floor_db"}


def _mel_bands_keys():
    assert MEL_BANDS <= set(REC_PLAYLIST), sorted(MEL_BANDS - set(REC_PLAYLIST))
    assert not MEL_BANDS & set(REC_COMPACT), sorted(MEL_BANDS & set(REC_COMPACT))
    assert len(REC_PLAYLIST["mel_bands_mean"]) == 128
    assert len(REC_PLAYLIST["mel_bands_std"]) == 128
    only = sonara.analyze_signal(_y, sr=SR, features=["mel_bands"])
    assert {k: only[k] for k in MEL_BANDS} == {k: REC_PLAYLIST[k] for k in MEL_BANDS}


test("mel_bands ships in playlist mode and on request", _mel_bands_keys)

TUNING = {"tuning_offset_cents", "tuning_confidence"}


def _tuning_keys():
    assert TUNING <= set(REC_PLAYLIST), sorted(TUNING - set(REC_PLAYLIST))
    assert not TUNING & set(REC_COMPACT), sorted(TUNING & set(REC_COMPACT))
    assert 0.0 <= REC_PLAYLIST["tuning_confidence"] <= 1.0
    only = sonara.analyze_signal(_y, sr=SR, features=["tuning"])
    assert {k: only[k] for k in TUNING} == {k: REC_PLAYLIST[k] for k in TUNING}
    # Abstention: noise agrees on no semitone grid, so the offset is a present
    # None next to a confidence below the 0.08 gate.
    noise = (0.1 * np.random.default_rng(0).standard_normal(_t.size)).astype(np.float32)
    rec = sonara.analyze_signal(noise, sr=SR, features=["tuning"])
    assert "tuning_offset_cents" in rec and rec["tuning_offset_cents"] is None, rec
    assert 0.0 <= rec["tuning_confidence"] < 0.08, rec["tuning_confidence"]


test("tuning ships in playlist mode and on request, and abstains on noise", _tuning_keys)

HPSS = "hpss_percussive_ratio"


def _hpss_keys():
    # Opt-in: compact and playlist leave it out, full computes it.
    for rec in (REC_COMPACT, REC_PLAYLIST):
        assert HPSS not in rec, rec["provenance"]["mode"]
    only = sonara.analyze_signal(_y, sr=SR, features=["hpss"])
    assert 0.0 <= only[HPSS] <= 1.0, only[HPSS]
    assert sonara.analyze_signal(_y, sr=SR, mode="full")[HPSS] == only[HPSS]
    # A steady tone is all horizontal structure, a click train all vertical.
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * _t)).astype(np.float32)
    clicks = np.zeros(_t.size, dtype=np.float32)
    clicks[SR // 4::SR // 2] = 1.0
    low = sonara.analyze_signal(tone, sr=SR, features=["hpss"])[HPSS]
    high = sonara.analyze_signal(clicks, sr=SR, features=["hpss"])[HPSS]
    assert 0.0 <= low < 0.05, low
    assert 0.95 < high <= 1.0, high
    # Class C, opt-in: a stored value survives the dict round trip, and a
    # refill needs the audio again.
    row = next(r for r in sonara.feature_dependencies() if r["name"] == "hpss")
    assert row["class"] == "frame_curves" and row["opt_in_only"] is True, row
    assert sonara.augment_analysis(only, []) == only
    assert sonara.augment_blocker(REC_PLAYLIST, "hpss") == "needs audio (frame_curves-class feature)"


test("hpss is opt-in (full or on request), reads ~0 on a tone and ~1 on clicks", _hpss_keys)

RHYTHM_LEVELS = {
    "rhythm_level_double_ratio", "rhythm_level_one_and_half_ratio", "rhythm_level_confidence",
}


def _rhythm_levels_keys():
    # Playlist and full compute it; compact does not.
    assert not RHYTHM_LEVELS & set(REC_COMPACT)
    full = sonara.analyze_signal(_y, sr=SR, mode="full")
    for rec in (REC_PLAYLIST, full):
        assert RHYTHM_LEVELS <= set(rec), rec["provenance"]["mode"]
    # Abstention: 5 s hold no 8 s frame, so both ratios are a present None
    # next to a zero confidence, and that survives the dict round trip.
    short = sonara.analyze_signal(_y, sr=SR, features=["rhythm_levels"])
    assert {k: short[k] for k in RHYTHM_LEVELS} == {
        "rhythm_level_double_ratio": None,
        "rhythm_level_one_and_half_ratio": None,
        "rhythm_level_confidence": 0.0,
    }, short
    assert sonara.augment_analysis(short, []) == short
    # A click every half second for 12 s is long enough to measure.
    clicks = np.zeros(12 * SR, dtype=np.float32)
    clicks[SR // 4::SR // 2] = 1.0
    only = sonara.analyze_signal(clicks, sr=SR, features=["rhythm_levels"])
    assert RHYTHM_LEVELS <= set(only), sorted(RHYTHM_LEVELS - set(only))
    assert 0.0 < only["rhythm_level_confidence"] <= 1.0, only["rhythm_level_confidence"]
    assert only["rhythm_level_double_ratio"] >= 0.0, only["rhythm_level_double_ratio"]
    assert only["rhythm_level_one_and_half_ratio"] >= 0.0, only["rhythm_level_one_and_half_ratio"]
    # Class C: stored values survive the dict round trip, and a refill
    # needs the audio again.
    row = next(r for r in sonara.feature_dependencies() if r["name"] == "rhythm_levels")
    assert row["class"] == "frame_curves" and row["opt_in_only"] is False, row
    assert sonara.augment_analysis(only, []) == only
    assert (
        sonara.augment_blocker(REC_PLAYLIST, "rhythm_levels")
        == "needs audio (frame_curves-class feature)"
    )


test("rhythm_levels ships in playlist mode, abstains below 8 s and round-trips", _rhythm_levels_keys)

STEREO_FIELD = {
    "stereo_side_ratio", "stereo_side_ratio_low",
    "stereo_correlation_mean", "stereo_correlation_p05",
}
STEREO_SR = 44100


def _write_stereo_wav(path, *channels):
    """16-bit WAV at STEREO_SR, one argument per channel."""
    pcm = np.round(np.column_stack(channels) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(STEREO_SR)
        w.writeframes(pcm.tobytes())


def _stereo_field_keys():
    t = np.arange(3 * STEREO_SR) / STEREO_SR
    tone = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
    low = 0.5 * np.sin(2 * np.pi * 60.0 * t)
    # 1 kHz is far above the 150 Hz edge, so the low share of the tone files
    # may be undefined; a 60 Hz file checks it.
    full_band = STEREO_FIELD - {"stereo_side_ratio_low"}

    def expect(rec, side, correlation):
        assert full_band <= set(rec), sorted(full_band - set(rec))
        assert abs(rec["stereo_side_ratio"] - side) < 0.02, rec["stereo_side_ratio"]
        for key in ("stereo_correlation_mean", "stereo_correlation_p05"):
            assert abs(rec[key] - correlation) < 0.02, (key, rec[key])

    with tempfile.TemporaryDirectory(prefix="sonara_stereo_") as tmp:
        def measure(name, *channels):
            path = os.path.join(tmp, name + ".wav")
            _write_stereo_wav(path, *channels)
            return path, sonara.analyze_file(path, features=["stereo_field"])

        # Antiphase (R = -L): all Side, correlation -1.
        anti_path, anti = measure("anti", tone, -tone)
        expect(anti, 1.0, -1.0)
        # Opt-in: compact and playlist leave it out, full measures a file.
        by_mode = {
            mode: sonara.analyze_file(anti_path, mode=mode)
            for mode in ("compact", "playlist", "full")
        }
        for mode in ("compact", "playlist"):
            assert not STEREO_FIELD & set(by_mode[mode]), mode
        expect(by_mode["full"], 1.0, -1.0)
        # Identical channels and a mono file (measured as L = R): no Side, +1.
        expect(measure("same", tone, tone)[1], 0.0, 1.0)
        expect(measure("mono", tone)[1], 0.0, 1.0)
        # A constant offset in one channel does not move the share.
        offset = measure("offset", tone + 0.1, tone)[1]
        assert abs(offset["stereo_side_ratio"]) < 0.02, offset["stereo_side_ratio"]
        # Antiphase below 150 Hz: the low band is all Side too.
        low_anti = measure("low_anti", low, -low)[1]
        assert abs(low_anti["stereo_side_ratio_low"] - 1.0) < 0.02, low_anti
        # Silence: nothing is defined, but the record is marked as measured.
        quiet = measure("silence", np.zeros(t.size), np.zeros(t.size))[1]
        assert not STEREO_FIELD & set(quiet), sorted(STEREO_FIELD & set(quiet))
        assert quiet["native_sample_rate"] == STEREO_SR
        # A signal is measured like a file: one channel reads as L = R.
        expect(sonara.analyze_signal(_y, sr=SR, features=["stereo_field"]), 0.0, 1.0)
        # Class A, opt-in: stored values survive the dict round trip, and a
        # refill needs the audio path.
        measured = STEREO_FIELD & set(anti)
        again = sonara.augment_analysis(anti, [])
        assert {k: again[k] for k in measured} == {k: anti[k] for k in measured}
        row = next(r for r in sonara.feature_dependencies() if r["name"] == "stereo_field")
        assert row["class"] == "audio" and row["opt_in_only"] is True, row
        rec = by_mode["compact"]
        assert sonara.augment_blocker(rec, "stereo_field") == "needs audio (audio-class feature)"
        aug = sonara.augment_analysis(rec, ["stereo_field"], audio_path=anti_path)
        assert {k: aug[k] for k in measured} == {k: anti[k] for k in measured}
        assert aug["native_sample_rate"] == STEREO_SR
        # Untouched compact fields keep their record values.
        assert aug["bpm"] == rec["bpm"]


test("stereo_field is opt-in (full or on request), exact on synthetic stereo", _stereo_field_keys)


def _roundtrip_optin():
    # 70 s: four_bar_starts needs 8 bars.
    rec = sonara.analyze_signal(
        np.tile(_y, 14), sr=SR,
        features=["bpm", "beats", "chroma", "structure", "beatgrid", "bar_levels",
                  "silence", "key_candidates", "chords", "fingerprint", "embedding"],
    )
    assert rec["four_bar_starts"], "the signal must yield 4-bar blocks"
    assert rec["segments"], "the signal must yield segments"
    assert all(set(s) == {"start_sec", "end_sec", "name"} for s in rec["segments"]), rec["segments"]
    for key in ("bar_low_db", "bar_mid_db", "bar_high_db", "bar_percussive_db"):
        assert rec[key], key
    aug = sonara.augment_analysis(rec, [])
    assert aug == rec, "opt-in fields (events, fingerprint, embedding) must survive"


test("empty augment round-trips opt-in fields exactly", _roundtrip_optin)


def _with_segments(segments):
    record = copy.deepcopy(dict(REC_PLAYLIST))
    record["segments"] = segments
    return record


def _segment_names_roundtrip():
    names = ["intro", "drop", None, "breakdown", "outro"]
    record = _with_segments([
        {"start_sec": float(i), "end_sec": float(i + 1), "name": name} for i, name in enumerate(names)
    ])
    assert sonara.augment_analysis(record, []) == record
    record["segments"][0]["name"] = "chorus"
    try:
        sonara.augment_analysis(record, [])
    except ValueError as e:
        assert "segments" in str(e), e
    else:
        raise AssertionError("an unknown section name must be rejected")


test("segment names survive the round trip, an unknown one is an error", _segment_names_roundtrip)


def _old_segments_untouched():
    # A record from before the names: a strength and no name, or neither.
    for extra in ({"strength": 0.4}, {"strength": None}, {}):
        old = [{"start_sec": 0.0, "end_sec": 2.5, **extra}, {"start_sec": 2.5, "end_sec": 5.0, **extra}]
        record = _with_segments(copy.deepcopy(old))
        aug = sonara.augment_analysis(record, ["key"])
        assert aug["segments"] == old, aug["segments"]
        assert "key" in aug
        aug.print()
        # The copy is the caller's own.
        aug["segments"][0]["start_sec"] = 1.0
        assert record["segments"] == old


test("segments of an old record come back unchanged, without a name", _old_segments_untouched)


# ------------------------------------------------------------
# Decode-free recompute equals a direct request over the same audio
# ------------------------------------------------------------
def _augment_equals_direct():
    aug = sonara.augment_analysis(REC_PLAYLIST, ["key", "key_candidates", "embedding"])
    direct_key = sonara.analyze_signal(_y, sr=SR, features=["key"])
    direct_k = sonara.analyze_signal(_y, sr=SR, features=["key_candidates"])
    direct_e = sonara.analyze_signal(_y, sr=SR, features=["embedding"])
    for k in ("key", "key_confidence", "key_camelot"):
        assert aug[k] == direct_key[k], (k, aug[k], direct_key[k])
    assert aug["key_candidates"] == direct_k["key_candidates"]
    assert aug["embedding"] == direct_e["embedding"]
    assert aug["embedding_version"] == direct_e["embedding_version"]
    # Untouched fields never cleared.
    assert aug["mfcc_mean"] == REC_PLAYLIST["mfcc_mean"]
    assert aug["bpm"] == REC_PLAYLIST["bpm"]


test("decode-free augment equals direct request (key/key_candidates/embedding)", _augment_equals_direct)


def _requested_features_union():
    rec = sonara.analyze_signal(_y, sr=SR, features=["bpm", "chroma"])
    aug = sonara.augment_analysis(rec, ["key"])
    req = aug["provenance"]["requested_features"]
    assert "key" in req and "bpm" in req and "chroma" in req, req
    assert req == sorted(req), "requested_features must stay sorted"
    assert "key" in aug and "key_camelot" in aug


test("requested_features becomes the sorted union after augment", _requested_features_union)


# ------------------------------------------------------------
# Blockers and errors
# ------------------------------------------------------------
def _unknown_feature():
    assert sonara.can_augment(REC_PLAYLIST, "nope") is False
    assert sonara.augment_blocker(REC_PLAYLIST, "nope") == "unknown feature"
    try:
        sonara.augment_analysis(REC_PLAYLIST, ["nope"])
    except ValueError as e:
        assert "unknown feature" in str(e), e
    else:
        raise AssertionError("unknown feature must be a hard error")


test("unknown feature: can_augment False, blocker string, hard error", _unknown_feature)


def _blocker_strings():
    assert sonara.can_augment(REC_PLAYLIST, "key") is True
    assert sonara.augment_blocker(REC_PLAYLIST, "key") is None
    # Case-insensitive lookup.
    assert sonara.can_augment(REC_PLAYLIST, "KeY") is True
    assert sonara.augment_blocker(REC_PLAYLIST, "zcr") == "needs audio (audio-class feature)"
    assert sonara.augment_blocker(REC_PLAYLIST, "bpm") == "needs audio (frame_curves-class feature)"


test("blocker strings: None when recomputable, needs-audio classes named", _blocker_strings)


def _missing_evidence():
    # A compact record has no chroma_mean → key is blocked.
    assert sonara.can_augment(REC_COMPACT, "key") is False
    blocker = sonara.augment_blocker(REC_COMPACT, "key")
    assert blocker.startswith("missing evidence:"), blocker
    assert "chroma_mean" in blocker, blocker
    try:
        sonara.augment_analysis(REC_COMPACT, ["key"])
    except ValueError as e:
        assert "audio" in str(e), e
    else:
        raise AssertionError("missing evidence without audio_path must raise")


test("missing evidence: blocker names the fields, no-audio augment raises", _missing_evidence)


def _missing_core_field():
    # Every analysis writes these fields: a record without one is damaged, and the
    # 0 or the empty list the reader puts there must not be calculated with.
    whole = dict(REC_PLAYLIST)
    for field, feature in (("duration_sec", "onset_density"), ("loudness_lufs", "embedding"),
                           ("beats", "embedding")):
        without = {k: v for k, v in whole.items() if k != field}
        for damaged in (without, {**whole, field: None}):
            assert sonara.can_augment(damaged, feature) is False, field
            assert sonara.augment_blocker(damaged, feature) == f"missing evidence: {field}"
            try:
                sonara.augment_analysis(damaged, [feature.upper()])
            except ValueError as e:
                assert field in str(e), e
            else:
                raise AssertionError(f"{feature} was calculated without {field}")
        added = sonara.augment_analysis(without, ["key"])
        assert "key" in added, "key does not read " + field
        # The gap stays a gap, or a second call would calculate with the 0.
        assert field not in added, f"{field} came back as {added.get(field)!r}"
        assert sonara.can_augment(added, feature) is False
    assert sonara.augment_analysis({**whole, "beats": []}, ["embedding"])["embedding"]
    # Optional and core fields missing together are named together.
    bare = {k: v for k, v in REC_COMPACT.items() if k != "loudness_lufs"}
    blocker = sonara.augment_blocker(bare, "embedding")
    assert "chroma_mean" in blocker and "loudness_lufs" in blocker, blocker


test("a missing core field is an error, not a zero", _missing_core_field)


def _schema_mismatch():
    stale = copy.deepcopy(dict(REC_PLAYLIST))
    stale["provenance"]["schema_version"] = 999
    blocker = sonara.augment_blocker(stale, "key")
    assert blocker == f"schema version mismatch (record 999, current {REC_PLAYLIST['provenance']['schema_version']})", blocker
    assert sonara.can_augment(stale, "key") is False
    try:
        sonara.augment_analysis(stale, ["key"])
    except ValueError as e:
        assert "schema_version" in str(e), e
    else:
        raise AssertionError("schema mismatch must be a hard error")


test("schema version mismatch: stable blocker string + hard error", _schema_mismatch)


def _ingestion_errors():
    try:
        sonara.augment_analysis({}, [])
    except ValueError as e:
        assert "provenance" in str(e), e
    else:
        raise AssertionError("a record without provenance must be rejected")
    broken = copy.deepcopy(dict(REC_PLAYLIST))
    broken["chroma_mean"] = "not a list"
    try:
        sonara.augment_analysis(broken, [])
    except ValueError as e:
        assert "chroma_mean" in str(e), e
    else:
        raise AssertionError("a mistyped field must be rejected naming the field")


test("ingestion fails fast naming the missing/mistyped field", _ingestion_errors)


def _json_lists_accepted():
    # JSON round-trips turn tuples into lists; ingestion must accept them.
    import json
    rec = sonara.analyze_signal(_y, sr=SR, features=["key_candidates", "bpm", "chroma"])
    revived = json.loads(json.dumps(dict(rec)))
    aug = sonara.augment_analysis(revived, ["key"])
    direct = sonara.analyze_signal(_y, sr=SR, features=["key"])
    assert aug["key"] == direct["key"], (aug["key"], direct["key"])


test("a JSON-revived record (tuples as lists) augments cleanly", _json_lists_accepted)


# ------------------------------------------------------------
# feature_dependencies map
# ------------------------------------------------------------
def _dependency_map_shape():
    deps = sonara.feature_dependencies()
    assert isinstance(deps, list) and len(deps) > 20
    by_name = {}
    for row in deps:
        assert set(row) == {"name", "class", "required_evidence",
                            "needs_extended", "opt_in_only", "full_only"}, row
        assert row["class"] in {"audio", "frame_curves", "scalars", "embedding"}, row
        assert isinstance(row["required_evidence"], list)
        for flag in ("needs_extended", "opt_in_only", "full_only"):
            assert isinstance(row[flag], bool)
        by_name[row["name"]] = row
    key = by_name["key"]
    assert key["class"] == "scalars" and key["required_evidence"] == ["chroma_mean"]
    assert key["needs_extended"] is True and key["opt_in_only"] is False
    assert by_name["zcr"]["class"] == "audio"
    assert by_name["bpm"]["class"] == "frame_curves"
    assert by_name["embedding"]["class"] == "embedding"
    assert by_name["beatgrid"]["opt_in_only"] is True
    assert by_name["tempo_curve"]["full_only"] is True
    # The map agrees with per-record augmentability on a fully-evidenced record.
    for row in deps:
        if row["class"] in ("scalars", "embedding"):
            assert sonara.can_augment(REC_PLAYLIST, row["name"]) is True, row["name"]
        else:
            assert sonara.can_augment(REC_PLAYLIST, row["name"]) is False, row["name"]


test("feature_dependencies rows carry class, evidence and routing flags", _dependency_map_shape)


# ------------------------------------------------------------
# Provenance bpm range
# ------------------------------------------------------------
def _bpm_range_visible():
    rec = sonara.analyze_signal(_y, sr=SR, bpm_min=70.0, bpm_max=140.0)
    assert rec["provenance"]["bpm_min"] == 70.0
    assert rec["provenance"]["bpm_max"] == 140.0
    assert "bpm_min" not in REC_PLAYLIST["provenance"]
    assert "bpm_max" not in REC_PLAYLIST["provenance"]
    # The recorded range survives the dict → struct → dict round trip.
    aug = sonara.augment_analysis(rec, [])
    assert aug["provenance"]["bpm_min"] == 70.0
    assert aug["provenance"]["bpm_max"] == 140.0


test("provenance carries the configured bpm range (absent when unset)", _bpm_range_visible)


# ------------------------------------------------------------
# Empty request
# ------------------------------------------------------------
def _empty_request():
    aug = sonara.augment_analysis(REC_PLAYLIST, [])
    # An empty feature request changes no recorded request.
    assert "requested_features" not in aug["provenance"]


test("an empty feature list changes no recorded request", _empty_request)


# ------------------------------------------------------------
# Audio fallback
# ------------------------------------------------------------
def _audio_fallback():
    wav_path = os.path.join(tempfile.mkdtemp(prefix="sonara_augment_wav_"), "tone.wav")
    pcm = np.clip(_y, -1.0, 1.0)
    frames = (pcm * 32767.0).astype("<i2")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(frames.tobytes())
    rec = sonara.analyze_file(wav_path, sr=SR, mode="compact")
    aug = sonara.augment_analysis(rec, ["chroma"], audio_path=wav_path)
    direct = sonara.analyze_file(wav_path, sr=SR, features=["chroma"])
    assert aug["chroma_mean"] == direct["chroma_mean"]
    # Untouched compact fields keep their record values.
    assert aug["bpm"] == rec["bpm"]
    # Segments from before the names are replaced when `structure` is asked for.
    rec["segments"] = [{"start_sec": 0.0, "end_sec": DUR, "strength": None}]
    aug = sonara.augment_analysis(rec, ["structure"], audio_path=wav_path)
    direct = sonara.analyze_file(wav_path, sr=SR, features=["structure"])
    assert aug["segments"] == direct["segments"], aug["segments"]
    assert all("name" in s and "strength" not in s for s in aug["segments"]), aug["segments"]


test("audio fallback recomputes a frame-curves feature from the file", _audio_fallback)


print()
print(f"passed: {passed}  failed: {failed}")
if failed:
    for name, err in errors:
        print(f"  FAILED {name}: {err}")
    sys.exit(1)
