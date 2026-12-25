# Consumer contract

For applications that store analysis records, and for Rust programs that depend on the `sonara` crate:
when a stored record can still be used, how to bring it up to date, and what the crate undertakes to keep.
What a key means is described in [Result fields](result-fields.md).

## Checking a stored record

1. **Schema.** Compare `provenance.schema_version` with `ANALYSIS_SCHEMA_VERSION`. If they differ, analyze
   the audio again. `augment_analysis` refuses such a record.
2. **Settings.** Compare `sample_rate`, `bpm_min`, `bpm_max` and `grid_mode` in `provenance` with those of
   the rest of your collection. Values made with other settings are not comparable: analyze again. A record
   without `grid_mode` was made with `"sonara"`.
3. **Features.** For each feature you need, check that it ran: see
   [Per-feature freshness](#per-feature-freshness). Fill in a missing one with `augment_analysis`.
   `can_augment` says whether that works without the audio.
4. **Vector and fingerprint.** Compare `embedding_version` with `SIMILARITY_VERSION`, and
   `fingerprint_version` with `FINGERPRINT_VERSION`. If the vector is of another version, analyze the audio
   again. If the fingerprint is, `augment_analysis` refuses the whole record: remove `fingerprint` and
   `fingerprint_version` first, then request the feature again.

In Python, for three features:

```python
import sonara

record = sonara.analyze_file("track.wav", mode="playlist")  # stands for a stored record

ran_if_present = {"tuning": "tuning_confidence", "beatgrid": "beat_times_sec", "loudness": "loudness_curve"}
if record["provenance"]["schema_version"] != sonara.ANALYSIS_SCHEMA_VERSION:
    record = sonara.analyze_file("track.wav", mode="playlist")
missing = [feature for feature, key in ran_if_present.items() if key not in record]
if missing:
    record = sonara.augment_analysis(record, missing, audio_path="track.wav")
```

Store every [key that is always present](result-fields.md#always-present), and the whole `provenance`.
`augment_analysis` stops only if `provenance.schema_version` is missing. A missing `bpm`, `beats`,
`onset_frames`, `duration_sec`, `loudness_lufs` or other basic value is read as 0 or as an empty list, and a
missing setting in `provenance` as the default, for example 22050 Hz.

The rules of augmenting are in [Python API](python-api.md#augmenting-a-stored-record) and
[Rust API](rust-api.md#augmenting-a-stored-record).

### Per-feature freshness

A new field does not change the schema version, so a record with the current schema can lack a feature. A
missing key does not prove that, though: some values are left out when they cannot be measured on the track.
A program that treats every missing key as "not computed" analyzes such tracks again and again.

This is how to tell whether a feature ran:

| Feature | It ran if |
|---|---|
| `tuning` | `tuning_confidence` is present. `tuning_offset_cents` can be `None` |
| `rhythm_levels` | `rhythm_level_confidence` is present. The two ratios can be `None` |
| `beatgrid` | `beat_times_sec` is present. `four_bar_starts` can be `None` |
| `structure` | `segments` is present and its entries have the key `strength`, which can be `None` |
| `time_signature` | `time_signature` is present. Its confidence can be absent |
| `loudness` | `loudness_curve` is present. The other keys can be absent |
| `fingerprint`, `native_dynamics`, `stereo_field`, `tags` | `provenance` says so, see below. All their keys can be absent |
| any other | any of its keys is present |

For the four features without a reliable key, read `provenance`: the feature is listed in
`requested_features`, or there is no such list and `mode` is `"full"`. If it ran and a key is absent, the
value is undefined for this input. When each key is absent is listed with the feature in
[Result fields](result-fields.md).

`provenance` does not name the build that made the record. If the feature is newer than your oldest
records, store `sonara.__version__` next to them.

`None` means that the measurement ran and could not decide. Running it again gives the same answer.

In Rust an absent key and `None` are both `Option::None`, and the same fields tell them apart.

`augment_analysis` writes every key of a group it finds in the record. A record from before
`four_bar_starts` or `strength` existed therefore gets them as `None` unless `beatgrid` or `structure` is
recomputed. Check for these keys before you augment.

## Versioning

| Version | Moves when |
|---|---|
| `ANALYSIS_SCHEMA_VERSION` | existing fields change their meaning or units, or are found by another method |
| `SIMILARITY_VERSION` | the layout, the scaling or the default weights of the similarity vector change |
| `SIMILARITY_PROFILES[name]` | the weights of that profile change |
| `FINGERPRINT_VERSION` | the format of the fingerprint changes |

- **An added field or function moves none of them.** Neither does a change in which keys a request returns.
- **The stored vector is unweighted.** Weights apply when two vectors are compared, so a new profile or a
  new weight table never requires new vectors. Scores you stored do depend on them.
- **The aggression components are an exception.** `aggression_harshness` and `aggression_tension` changed
  their formula and unit within schema 8. A record that also has the key `aggression_forcefulness` holds the
  old values, from 0 to 1, which are not comparable: request `aggression` again. Look for that key before
  augmenting anything else, because the returned copy leaves it out. The present values can exceed 1.

### Removed fields

Descriptors without a published formula were removed
([ADR-003](decisions/ADR-003-sourced-descriptors.md)). Requesting one by name is an unknown-feature error.

- Features: `energy`, `danceability`, `valence`, `acousticness`, `vocalness`, `instrumentalness`, `mood`.
- Keys of features that remain: `energy_curve`, `energy_curve_hop_sec`, `energy_level` and the `energy` of
  a segment in `structure`; `aggression_forcefulness` and `aggression_rhythm` in `aggression`.

A stored record that has these keys is accepted; the copy `augment_analysis` returns leaves them out.

In the similarity vector, places 37, 46 and 47 held removed descriptors. They now hold 0.5 and weigh 0 in
both profiles, without a new version, so vectors of schema 8 can be compared whether they
were made before the removal or after it. Scores computed while the places had weight
differ from those computed now. A classifier trained on whole vectors has to be trained again.

### Schema 8

Fresh values differ from those of a schema 7 record in these fields:

| Fields | Difference |
|---|---|
| `bpm`, `bpm_raw`, `beats` and what is counted on them | The beats follow another onset envelope and keep their count through a breakdown. A steady track gets one constant grid |
| `bpm_confidence`, scores in `bpm_candidates` | The score no longer depends on the length of the track |
| `tempo_curve`, `tempo_variability`, `grid_stability` | Measured between sub-frame beat positions |
| `downbeats` | The bar starts where sections change, and has three beats when the meter is triple |
| `time_signature` and its confidence | Another method, which answers only `"4/4"`, `"3/4"` or `"N/A"` |
| `segments`, `intro_end_sec`, `outro_start_sec` | Sections are cut on bars; intro and outro follow the low end |
| `chord_sequence`, `chord_events`, `chord_change_rate`, `predominant_chord` | Peaks just below C count toward C, and the chords follow the new beats |
| `loudness_lufs`, `replaygain_db` | Gated loudness of the input channels instead of an ungated value of the mono mix |
| `spectral_flatness_*`, `spectral_contrast_*` | Silent frames are left out |
| `embedding` | Places built from the fields above. `SIMILARITY_VERSION` did not move, so the version alone does not reveal it: replace the vector together with the record |

### Schema 7

Compared with schema 6, `bpm` and `bpm_raw` are the period of the tracked beats instead of the
autocorrelation peak, the beats follow the lower bands, and `beats`, `downbeats` and `onset_frames` lie one
frame earlier.

## Standing boundaries — what sonara undertakes to hold

For Rust programs that build on the crate:

- **Typed values.** `analyze_file`, `analyze_channels` and `analyze_signal` take an `AnalysisConfig` and
  return a `TrackAnalysis`; errors are `SonaraError`. The crate has no serialization layer and does not
  need one to be used.
- **Self-describing results.** Every result carries `provenance` with the rate and hop that turn frame
  indices into seconds. Chords and sections carry their own times.
- **The core crate stays free of PyO3 and NumPy**, directly and through other crates. They belong to
  `sonara-python`.
- **`default = []`.** Platform acceleration (`accelerate`) is opt-in.
- **No machine-learning runtime in the default features.** The network behind the high precision grid
  presets is evaluated by code of this repository.
- **Versioned vector layouts.** A layout is never reinterpreted without a new version. A learned vector
  would get its own field and version, not the `embedding` field.
- **`analyze_signal` and `analyze_channels` stay independent of file decoding.** All decoders are compiled
  in today. If they ever become optional, these two functions have to work without them.
