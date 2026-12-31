# Changelog

All notable changes to sonara are documented in this file.

## [Unreleased]

In track analysis `key_confidence` changes and opt-in `repet_foreground` is
added. Everything else below is about toolbox functions.

### Added

- **REPET-SIM foreground share (`repet_foreground`):** opt-in track analysis
  feature yielding `repet_foreground_ratio` (`0..1`), the Wiener-masked share
  of non-repeating foreground spectral energy above 200 Hz.

- **Chroma and tonal space:** `chroma_cqt`, `chroma_cens`, `chroma_vqt`,
  `tonnetz` and `pitch_to_chroma`. `cqt` and `vqt` take `tuning`, in fractions
  of a bin; `vqt` also takes `intervals` (`"equal"`, `"pythagorean"`, `"ji3"`,
  `"ji5"`, `"ji7"` or a list of ratios).
- **Structure and sequence:** `recurrence_matrix`, `cross_similarity`,
  `recurrence_to_lag`, `lag_to_recurrence`, `timelag_filter`, `path_enhance`,
  `diagonal_filter`, `checkerboard_kernel`, `diagonal_convolve`,
  `recurrence_novelty`, `agglomerative`, `subsegment`, `dtw`,
  `dtw_backtracking`, `path_to_steps`, `fill_off_diagonal`, `rqa`, `viterbi`,
  `viterbi_discriminative`, `viterbi_binary`, the four `transition_*`
  matrices, `delta`, `stack_memory` and `shear`.
- **Rhythm and onsets:** `tempogram`, `fourier_tempogram`, `hybrid_tempogram`,
  `tempogram_ratio`, `plp`, `onset_strength_multi` and `peak_pick`, with the
  methods `"greedy"`, `"dp_value"` and `"dp_count"`. `onset_strength` takes
  `lag`, `max_size` and `detrend`; its default result is unchanged.
- **Pitch spectrograms and decomposition:** `frequency_filterbank`,
  `logfrequency`, `pitch_filterbank`, `logfrequency_spectrogram`,
  `pitch_spectrogram`, `pitch_basis`, `semitone_filterbank`, `iirt` and the
  module `sonara.decompose` with `hpss`, `decompose_nmf`, `pitch_nmf` and
  `nn_filter`.

### Changed

- **Breaking: `key_confidence` is the correlation of the track with the profile
  of its key**, from 0 to 1, and equals the score of the first of
  `key_candidates`. It was the lead of the best key over the second best, which
  followed agreement with other programs less well. `key`, `key_camelot`,
  `key_candidates` and `embedding` do not change. Stored values cannot be
  compared with new ones, the schema version does not tell them apart, and
  thresholds need new numbers. With the first two scores `s1` and `s2` of
  `key_candidates` the old value is `(s1 - s2) / s1`, or 0 when `s1` is 0. The
  `confidence` that Rust `detect_key` returns changes in the same way.
- **Breaking (Rust): new signatures** of `recurrence_matrix`,
  `cross_similarity`, `recurrence_to_lag`, `lag_to_recurrence`, `path_enhance`,
  `subsegment`, `rqa`, `diagonal_filter`, `nn_filter`, `semitone_filterbank`,
  `iirt`, `tonnetz` and `cq_to_chroma`. `tempogram_ratio` loses `sr` and
  `hop_length`, which had no effect.
- **`cqt` and `vqt` refuse a row above the Nyquist frequency** with
  `ValueError`; its sound used to fold down.
- **Absurd arguments raise `ValueError`** in the toolbox functions whose
  memory or time follows from an argument, such as cents passed as `tuning`.
  They used to panic, end the process or run without end. The length of the
  audio is not limited.
- **Differences from librosa** that are meant to stay: linked identical frames
  have affinity 1, `cqt` and `vqt` follow their definition for bands that reach
  below 0 Hz, and `logfrequency_spectrogram` and `pitch_spectrogram` need a
  number for `tuning` when only `S` is given.

### Fixed

- `vqt` with a large `gamma`, or with few notes per octave, returned a wrong
  level in the low rows: up to three times too much at `gamma=400`. The usual
  grids are bit-identical.
- Rust `iirt` and `semitone_filterbank` did not filter; they are now a
  multi-rate bank of elliptic filters. `dsp::iir::sosfiltfilt` and `filtfilt`
  run the whole cascade with steady initial conditions.
- Rust `tonnetz` follows Harte, Sandler and Gasser (2006), `cq_to_chroma`
  respects `bins_per_octave` and `fmin`, `subsegment` looks at the data, and
  `recurrence_to_lag` and `lag_to_recurrence` undo each other.
- Rust `decompose_nmf` reconstructs quiet input: below a maximum of about
  `1e-8` it returned nothing useful. The result no longer depends on the level.
- Rust `onset_strength_multi` with an even `max_size` took the maximum over one
  band too many. `max_size` of 0 is now an error; it used to have no effect.
- Rust `transition_cycle` with one state gives a row that sums to 1.
- Two wrong arguments raise `ValueError` instead of giving wrong numbers:
  `frequencies` in `perceptual_weighting` that do not match the rows, and an
  unknown `norm` in Python `mel`, which takes `"slaney"` in any case, or
  `"none"`.
- Rust `viterbi` refuses a `log_init` of the wrong length instead of
  panicking.

## [0.3.8] - 2026-12-30

Analysis schema 8 (`ANALYSIS_SCHEMA_VERSION = 8`, `SIMILARITY_VERSION = 2`,
`FINGERPRINT_VERSION = 1`), pure MIT licensing with no bundled ML models or
vendored decoders, a unified native-channel analysis path with EBU R128
loudness and 54+ new descriptor fields, repaired toolbox implementations, and
a two-stage compute and decoding performance overhaul.

### Changed

- **One path for every input.** `analyze_file`, `analyze_batch` and
  `analyze_signal` all go through the new Rust entry
  `analyze_channels(channels, channels_sr, sr, config)`: loudness, dynamics and
  the stereo field are measured on the input's own channels at their own sample
  rate, then the channels are mixed to mono and resampled to the analysis rate
  for everything else. The Rust `analyze_signal` is its one-channel case.
- **Python `analyze_signal` takes channels.** `y` is a mono array or a 2-D
  array shaped `(channels, samples)`; `sr` is the rate of `y` and the new
  `target_sr` is the rate the analysis runs at (default: `sr`). A 2-D array
  with more channels than samples raises `ValueError`. `native_dynamics`,
  `amplitude_envelope` and `stereo_field` are computed for signals as for
  files; only `tags` stays file-only.
- **Loudness is the EBU R128 measurement.** `loudness_lufs` is the gated
  integrated loudness of ITU-R BS.1770-5 / EBU Tech 3341, measured on the
  channels at their own rate; it was an ungated measurement of the mono mix at
  the analysis rate. It reads `-70.0` for digital silence and for a signal
  under 400 ms. The `loudness` group (`true_peak_db`, `replaygain_db`,
  `loudness_curve`, `loudness_momentary_max_db`, `loudness_short_term_max_db`,
  `loudness_range_lu`) comes from the same measurement, and a key of the group
  is absent when its value is undefined. With more than six channels the
  loudness is measured on the mono mix as one channel. `augment_analysis` with
  `loudness` rewrites `loudness_lufs` together with the group.
- **Analysis schema 8** (`ANALYSIS_SCHEMA_VERSION` moves from `7` to `8`;
  `SIMILARITY_VERSION` stays `2`). Field meanings and units are unchanged
  except for `time_signature`, but these stored schema-7 values differ from a
  fresh run: the chord fields (`chord_sequence`, `chord_events`,
  `chord_change_rate`, `predominant_chord`); `loudness_lufs` and
  `replaygain_db`; `spectral_flatness_*` and `spectral_contrast_*`, which cover
  the sounding frames only; `dissonance`; `key`, `key_confidence`, `key_camelot`
  and `key_candidates`; `embedding` dimensions 25-30, 34, 39 and 41-45, and the
  free places 37, 46 and 47; `beats`, `bpm`, `bpm_raw` and the fields measured
  on the beats;
  `downbeats`, chosen where the sections change and on a 3-beat bar
  where the meter reads `"3/4"` and a 4-beat bar otherwise; `segments`, now
  named sections, with `intro_end_sec` and `outro_start_sec`; `time_signature`, which
  answers only `"4/4"`, `"3/4"` or `"N/A"`, with `time_signature_confidence`;
  `tempo_curve`, `tempo_variability` and `grid_stability`, measured between
  sub-frame beat positions; the scores in `bpm_candidates` and
  `bpm_confidence`. `augment_analysis` rejects a schema-7 record.
- **Beat envelope on log1p power.** The beat tracker follows the positive
  flux of `ln(1 + P)` of the mel power below 3.2 kHz instead of the flux of
  its dB copy (madmom's `LogarithmicSpectrogram`; Böck, Krebs & Schedl 2012).
  The tempo envelope is unchanged. `beats`, and with them `bpm`, `bpm_raw`,
  `bpm_confidence`, `downbeats`, the beat-synchronous chord fields
  and the other fields measured on the beats, can differ on every track.
- **Beats through breakdowns.** The beat tracker steps a whole number of
  frames, so through a stretch without onsets its beats drifted by up to half
  a frame per beat and could lose or gain a beat, which moved the bar phase
  for the rest of the track. Between two beats held by an onset (local score
  above the track's mean and the largest within half a beat period) the
  number of beats is now `round(span / period)`; where the tracker placed a
  different number, the beats between them are spaced evenly. `bpm` is
  unchanged; `beats`, `downbeats` and what follows them can differ on tracks
  with breakdowns.
- **One grid for a steady track.** When the strong beats show a constant
  integer tempo, `beats` are the points of one grid at that tempo, from the
  start of the signal to the end of the sound, at the mean phase of the
  tracked beats. The tracker could stay off the beat through a whole breakdown,
  does not hear a beat in the first frame and drops the weak beats of an
  ending. `tempo_curve`
  is measured on the grid, one value per interval of `beats`, so on such a
  track it reads `bpm` throughout and `tempo_variability` about 0. `bpm` and
  `grid_stability` are unchanged; other tracks keep the tracked beats. The
  meter of a track on a grid is read at the sub-frame beat times, which removes
  some false `"3/4"`.
- **`downbeats` follow the sections, not the kick.** The bar phase is the
  beat offset within a 4-bar period where the music changes most: the whole
  mel spectrum, the chroma and the mel bands below 200 Hz and above 5 kHz each
  vote by Foote novelty of beat-synchronous means over an 8-bar window (Zehren,
  Alunno & Bientinesi 2020), and the offset with most votes wins (Automix's
  aggregation). Beats that hold one tempo are counted on one grid, so a beat lost
  or added in a breakdown does not shift the bars after it. Tracks with fewer
  than 8 bars of beats keep the kick-based choice. The bar is 3 beats long where
  the meter reads `"3/4"`, whether or not `time_signature` is requested, and 4
  beats otherwise.
  `beatgrid` now needs the extended pass (for the chroma), so
  `features=["beatgrid"]` alone runs it.
- **Breaking: `segments` are the named sections of a club track.** Each entry is
  `{start_sec, end_sec, name}`, where `name` is `"intro"`, `"drop"` (low end and
  percussive sound both in full force), `"breakdown"` (both clearly fallen),
  `"outro"` or `None` for an undecided section. The list is short, has no gaps
  and never repeats a name in two neighbours. The edges are bar starts, chosen
  by the CBM segmentation (Marmoret, Cohen & Bimbot, TISMIR 2023) on the log mel
  spectrum of every bar, read at -18 LUFS of the mono mix whatever the level of
  the file. A track that is silent, constant or shorter than 16
  bars is one segment without a name; the novelty boundaries are gone.
  `intro_end_sec` is the end of the `intro` and `outro_start_sec` the start of
  the `outro`, `0` and the duration without one. `features=["structure"]` now
  also computes the beat grid, the meter, the band powers and the percussive
  separation, and returns none of them. `augment_analysis` hands segments stored
  without a `name` back unchanged unless `structure` is requested. In Rust,
  `SegmentEvent` has `name: Option<SectionName>`, with the new enum
  `SectionName`, and `structure::analyze_structure` takes the `ln(1 + P)` mel
  power, the bar starts and the powers per frame.
- **`full` mode computes every registered feature**, the opt-in ones included;
  `compact` and `playlist` leave the opt-in ones out. `rhythm_levels` is part
  of `playlist` and `full`. A `features=[...]` list still replaces the mode.
- **Python input is checked.** `analyze_signal` takes floating-point samples
  only and raises `TypeError` otherwise (integer PCM used to come out about
  90 dB too loud).
  `similarity` and `embedding_distance` raise `ValueError` for vectors of
  different lengths or with a non-finite component. `load` with `mono=False`
  is an error for a multi-channel file.
- **Source layout.** `sonara/src/analyze.rs` is the module's description and
  public names; its code lives in `sonara/src/analyze/` (`registry`, `config`,
  `track_analysis`, `input`, `tables`, `frame_pass`, `pipeline`, `augment`),
  and each feature's formula in a file of its own under `sonara/src/feature/`
  or in `beat.rs` and `tonal.rs`. `sonara/src/core/audio.rs` is
  split the same way into `core/audio/`. Every `sonara::analyze::...` and
  `sonara::core::audio::...` path and every output value is unchanged.
- **`aggression` becomes `psychoacoustics` and follows published standards.**
  `aggression_harshness` is now `sharpness`, the sharpness in acum of DIN 45692 (over
  the loudness of ISO 532-1), and `aggression_tension` is now `roughness`, the
  roughness in asper of ECMA-418-2:2025, both on the mono mix at the input's own rate.
  They were fixed formulas clamped to `[0, 1]`; they now have no upper limit, and old
  values are not comparable. The old feature name in `features=[...]` is an unknown
  feature name, and code that reads the old keys finds nothing. The feature takes more
  processor time.
- **`dissonance` follows a published formula.** It is the roughness of Hutchinson and
  Knopoff (1978) between the spectral peaks, averaged over the sounding frames and limited
  to 1. The old value divided by the sum of the pair weights: it could not exceed 0.18, a
  faint partial counted like a loud one, and silence lowered it. Old and new values are not
  comparable, so set thresholds again; place 41 of `embedding` holds the new value, and
  distances to stored vectors shift. The functions `dissonance` and `dissonance_from_peaks`
  use the same formula; the second has no upper limit and raises `ValueError` for lists of
  different lengths.
- **Key profiles for electronic music.** The key is found with the profiles `bgate` of
  Faraldo, Jordà and Herrera (2017), the default of Essentia's `Key`, instead of
  `temperley2005`. `key`, `key_confidence`, `key_camelot` and `key_candidates` of many
  tracks change, major keys become rarer, and places 43 to 45 of `embedding` follow the key,
  so distances to stored vectors shift. The profiles come from electronic dance music and
  may suit other music less.
- **Three free places in `embedding`.** The vector keeps its 48 places and their
  order, but places 37, 46 and 47 (counted from 0), which held danceability, energy
  and valence, are 0.5 for every track and weigh 0 in both similarity profiles, so
  `similarity` and `embedding_distance` return other scores for the same pair. A
  classifier trained on earlier vectors must be retrained.
- **Type stubs (`python/sonara/__init__.pyi`, `feature.pyi`).** Removed the
  runtime-absent `AnalysisResult` alias, prefixed internal stub-only helper
  aliases with `_`, declared `TrackAnalysis.__repr__`, and widened the
  documented `"roughness"` record key to `Optional[float]` to match runtime.
- **Extension exports & manifests.** Removed duplicate top-level registration
  of 13 `beat`/`onset`/`filters`/`tonal` functions in `sonara-python/src/lib.rs`
  so `sonara._sonara.__all__` lists every name once, dropped five redundant
  re-imports in `python/sonara/__init__.py`, removed unused direct `ndarray`
  and `num-complex` entries from `sonara-python/Cargo.toml` (using
  `numpy::Complex32`), and removed the redundant `pyo3/extension-module`
  feature from `pyproject.toml`.
- **Value-preserving core & bindings hygiene.** Consolidated four identical
  `NOTE_NAMES` tables into `core::notation::NOTE_NAMES`, shared STFT setup
  across `onset_strength_{energy,phase,complex}` in `onset.rs`, removed dead
  locals/branches (`_bin_points`, `_n_oct_bins`, duplicate `sr == FP_SR` check
  in `fingerprint.rs`, unused `_py` parameters and dead `#[allow]` in
  `sonara-python`), and corrected stale doc comments. Zero computed descriptor
  values changed.

### Added

- **Native RIFF/WAV reader (`default = ["native-wav"]`).** Built-in 240 KiB
  block WAV parser and reader supporting 8/16/24/32-bit PCM, 24-in-32
  `WAVE_FORMAT_EXTENSIBLE` (validating `valid_bits_per_sample`), 32/64-bit IEEE
  float, odd-length RIFF chunk padding, and arbitrary-length `fact` chunks, with
  automatic fallback to Symphonia 0.6.1 for compressed WAVs.
  Disable at compile time with `--no-default-features` or override at runtime
  with `SONARA_WAV_DECODER=symphonia`.
- **More in `TrackAnalysis.print()`.** The summary also shows the tuning, the
  rhythm levels, the percussive share, sharpness, roughness, the stereo width,
  the sample peak, the crest factor, the original year and the tempo range. A
  tuning, rhythm levels or time signature that could not be decided read
  `undecided`, with the confidence.
- **Type information.** The package carries `py.typed`, so type checkers use its
  stubs, which now also know `sonara.__version__` and the functions of
  `sonara.feature`.
- `beat_times_sec` in `beatgrid`: the time of every beat in seconds, not
  rounded to frames.
- `four_bar_starts` in `beatgrid`: the downbeats that start a 4-bar block, from
  the vote that places the bars; `None` with fewer than 8 bars of beats. For
  electronic music with a steady beat; weak on pop songs so far. In Rust,
  `beatgrid::detect_downbeats_phrase` returns `BarStarts` with both lists.
- **EBU R128 loudness on the channels**, in the `loudness` group (`full` mode
  or `features=["loudness"]`): integrated loudness (`loudness_lufs`), true peak
  (`true_peak_db`), momentary and short-term maxima
  (`loudness_momentary_max_db`, `loudness_short_term_max_db`), loudness range
  (`loudness_range_lu`) and the short-term curve (`loudness_curve`).
  `loudness_short_term_max_db` is a new key.
- `native_sample_rate` and `native_channels`, the rate and the number of
  channels the channel features were measured on. Both are part of every
  result.
- `native_dynamics` (`full` mode or by name): `sample_peak_dbfs`,
  `crest_factor_db`, `crest_factor_frame_mean_db`.
- `amplitude_envelope` (`full` mode or by name): `amplitude_envelope`,
  `amplitude_envelope_hop_sec`, `amplitude_envelope_frame_sec`.
- `stereo_field` (`full` mode or by name): `stereo_side_ratio`,
  `stereo_side_ratio_low`, `stereo_correlation_mean`, `stereo_correlation_p05`.
- Frame statistics, returned with their base feature:
  `rms_{std,delta_mean,iqr,p10,p90}`, `zero_crossing_rate_std`,
  `spectral_centroid_{std,delta_mean,iqr}`,
  `spectral_bandwidth_{std,delta_mean}`, `spectral_rolloff_{std,p10,p90}`,
  `spectral_flatness_{std,iqr,p10,p90}`, `spectral_contrast_std`,
  `mfcc_{std,delta_mean}`, `chroma_{std,delta_mean}`.
- `spectral_shape` (`playlist` and `full`): `spectral_skewness_mean`,
  `spectral_kurtosis_excess_mean`, `spectral_slope_db_per_octave_mean`,
  `spectral_decrease_mean`.
- `spectral_texture` (`playlist` and `full`): `spectral_flux_mean`,
  `spectral_flux_std`, `spectral_crest_mean`, `spectral_entropy_mean`,
  `spectral_irregularity_mean`.
- `mel_bands` (`playlist` and `full`): `mel_bands_mean`, `mel_bands_std`,
  `mel_bands_floor_db`.
- `tuning` (`playlist` and `full`): `tuning_offset_cents`,
  `tuning_confidence`.
- `rhythm_levels` (`playlist` and `full`): `rhythm_level_double_ratio`,
  `rhythm_level_one_and_half_ratio`, `rhythm_level_confidence`.
- `hpss` (`full` mode or by name): `hpss_percussive_ratio`.
- `bar_levels` (`full` mode or by name): `bar_low_db`, `bar_mid_db`,
  `bar_high_db`, `bar_percussive_db`, the level of three bands and of the
  percussive sound in every bar, one value per entry of `downbeats`.

### Removed

- **Vendored Hound (`vendor/hound-3.5.1`).** Replaced by the built-in native
  RIFF/WAV reader; `[patch.crates-io]` overrides and Hound license/sdist
  entries are removed.
- **Breaking: descriptors whose formulas had no published source.** Requesting a
  removed feature by name is an unknown-feature error. Gone are:
  - the features `energy`, `danceability`, `valence`, `acousticness`, `vocalness`,
    `instrumentalness` and `mood` with their keys (`mood_happy`,
    `mood_aggressive`, `mood_relaxed` and `mood_sad` for the last);
  - in `structure`: `energy_curve`, `energy_curve_hop_sec`, `energy_level` and the
    `energy` of each segment;
  - in `aggression`: `aggression_forcefulness` and `aggression_rhythm`;
  - in Rust: the matching `TrackAnalysis`, `StructureResult` and `SegmentEvent`
    fields; `energy`, `danceability_heuristic`, `danceability_dfa`, `valence`,
    `acousticness`, `mood_scores` and `MoodScores` in `perceptual`; the module
    `vocal`; `structure::energy_level_from_energy`; and the RMS, centroid,
    bandwidth and onset arguments of `structure::analyze_structure`.
- Rust: `perceptual::loudness_lufs` and, in `loudness_ext`, `loudness_metrics`,
  `LoudnessMetrics`, `loudness_curve`, `loudness_momentary_max_db` and
  `loudness_range_lu`. `native_dynamics::ebur128` is the loudness measurement
  that replaces them; the result keys keep their names.
- The `rhythmic_regularity` and `onset_bands` features and their keys:
  `rhythmic_regularity`, `rhythmic_regularity_label`,
  `rhythmic_regularity_confidence`, `rhythmic_regularity_candidates`,
  `onset_strength_bands` and `onset_band_edges_hz`; and the standalone
  `onset_strength_bands()` function. Either name in `features=[...]` is an
  unknown feature name. No other output changes.
- The bundled aggression model: the result keys `aggression_score` and
  `aggression_confidence`, `provenance["aggression_model_id"]`, the Python
  functions `aggression_score`, `analyze_aggression_file`,
  `analyze_aggression_signal` and `analyze_aggression_batch`, the constants
  `AGGRESSION_MODEL_VERSION`, `AGGRESSION_SAMPLE_RATE`,
  `AGGRESSION_EMBEDDING_VERSION`, `AGGRESSION_MODEL_ID` and
  `LEGACY_AGGRESSION_MODEL_ID`, the Rust module `sonara::aggression`, and the
  `aggression` Cargo feature with its FerricML and SHA-2 dependencies. The
  feature `psychoacoustics` returns `sharpness` and `roughness`, measured from the
  signal and part of every build.
- The vocal-presence model: the `vocalness_model=` keyword of `analyze_file`,
  `analyze_signal`, `analyze_batch` and `augment_analysis` with its `"bundled"`
  shorthand, `provenance["vocalness_model_id"]`, the Python module
  `sonara.vocal_model`, the Rust module `sonara::vocal_model` with
  `AnalysisConfig::vocalness_model` and
  `AnalysisProvenance::vocalness_model_id`, and the packaged model file
  `vocalness_v2.json`.
- The genre model socket: the `genre_model=` keyword of `analyze_file`,
  `analyze_signal`, `analyze_batch` and `augment_analysis`, the result keys
  `genre` and `genre_confidence`, `provenance["genre_model_id"]`, the Python
  module `sonara.genre`, the Rust module `sonara::genre` with
  `AnalysisConfig::genre_model`, `AnalysisProvenance::genre_model_id` and the
  `TrackAnalysis` fields `genre` and `genre_confidence`, the error variant
  `SonaraError::ModelError` and the `"model"` value of `error_kind`. The file's
  metadata tag `tags["genre"]` stays. No other output changes.
- Rust items that nothing in the library or its bindings used: the type
  aliases `AudioBufferView`, `MultiChannelAudio`, `StftView`,
  `SpectrogramView`, `ArrayDynFloatView` and `ArrayDynComplex`;
  in `util::utils`, `valid_int`, `abs2_real`, `phasor_scalar`, `dtype_r2c` and
  `dtype_c2r`; `core::convert::hz_to_mel_array` and `mel_to_hz_array`;
  `core::spectrum::power_to_db_1d`; `filters::wavelet_lengths` and
  `filters::mr_frequencies`. No output changes.
- Rust `PadMode::Symmetric` and `PadMode::LinearRamp`, which never padded.
- **Breaking (Rust):** removed never-constructed `SonaraError::ConvergenceFailed`
  and `SonaraError::NoPitchDetected` variants and their unreachable match arms
  in `sonara-python/src/error.rs`.
- **Breaking (`sonara.display`):** removed unused `NoteFormatter`, three unused
  imports (`warnings`, `matplotlib.axes`, `LinearSegmentedColormap`), and four
  redundant `elif` branches in `specshow`; updated `TimeFormatter`, `cmap`, and
  `specshow` docstrings to state that compatibility parameters (`lag`, `robust`,
  `fmin`, `fmax`) have no effect while keeping their signatures unchanged.
- Removed unbuildable orphan `bench/mik-bpm-2026-07/export_bpm_tsv.rs`.

### Fixed

- `augment_analysis` rebuilds `embedding`, `key` and the other decode-free
  features from the values the same call re-measures. With `bpm` or `beats` in
  the call, the vector was computed from the old ones.
- `pyin` counted the shortest lag twice and read 440 Hz as about 307 Hz.
  `melody_separate`, which masks the harmonics of that pitch, follows.
- `pyin` reads silence as unvoiced with `f0` NaN, and a pause no longer spoils
  the pitch around it: 440 Hz read as 148 Hz before the pause and as `fmin`
  after it. The decoding now follows librosa: the log floor, frames without a
  candidate, the switch between voiced and unvoiced, and the triangular pitch
  transitions of the Rust `sequence::transition_local`, which were uniform.
  As in librosa, some frames of plain noise still get a low pitch.
- `yin` and `pyin` refine the period in the right direction (660 Hz read as
  676 Hz), and their difference function no longer favours long periods.
- `piptrack` moves a spectral peak towards its true frequency, not away from
  it (447 Hz read as 457 Hz).
- `estimate_tuning` and `pitch_tuning` find the tuning: a tone 0.27 semitone
  sharp read as 0.00. As in librosa, only the clear peaks between 150 and
  4000 Hz count and the result is the commonest deviation, not the median.
  `resolution` now sets its step and must be between 0 and 1, and the result is
  a fraction of a bin, so it changes when `bins_per_octave` is not 12.
- `get_duration` divides by the channel count for formats other than WAV: a
  stereo FLAC read twice its length.
- A chord window of digital silence is `"N"`, not `"C"`. `predominant_chord` is
  `"N"` only when the track has no chord.
- A click of up to one hop no longer ends `leading_silence_sec` or
  `trailing_silence_sec`: the sounding run has to be longer than the overlap of
  the frames. The end of a steady beat grid follows the same rule.
- A panic or a bad file fails that file only, not the whole `analyze_batch`
  call. Non-finite samples are rejected before resampling.
- An MP3, FLAC, M4A or OGG file whose header claims more audio than memory can
  hold no longer ends the process. The file gives what its data hold, or an
  error of its own, and the other files of an `analyze_batch` are not affected.
- `augment_analysis` raises `RuntimeError` when it fails inside, for example on
  damaged numbers in the stored record. It could raise a `PanicException`,
  which `except Exception` does not catch.
- MP3 tags: `tags.original_year` is read from `TXXX` frames named
  `originalyear` or `originaldate`, and the day and month of a `TDAT` frame are
  no longer taken for `tags.year`.
- `augment_analysis` always uses the tempo range of the record. `bpm_min` and
  `bpm_max` of the call have no effect any more: on a record analyzed without a
  range they put the new fields at another tempo than the old ones. To change
  the range, analyze the track again.
- `augment_analysis` raises `ValueError`, and `can_augment` is `False`, when a
  feature is calculated from a field that every analysis writes and the record
  lacks, such as `duration_sec`. It was read as zero and written into the result.
- `similarity` refuses a record whose `embedding_version` is not this build's,
  also against a vector or a record of the same foreign version, and two
  records of different analysis schemas, whose embeddings are built from
  differently measured values. An `embedding` of `None` raises `ValueError`
  instead of `TypeError`.
- `fingerprint_match` refuses every foreign `fingerprint_version`; one that was
  not a whole number, such as `"2"`, was skipped.
- Bad settings fail once, before any file is read: an unknown feature name or
  an invalid tempo range raises one `ValueError`.
- Single Python calls (`analyze_file`, `analyze_signal`, `augment_analysis`,
  `load`) release the GIL while the Rust code runs.
- `analyze_batch` with `progress` no longer hangs when another thread calls a
  function such as `stft` at the same time. `progress` is now called in the
  thread that called `analyze_batch`, not in a worker thread, and `done`
  arrives in order. `KeyboardInterrupt` and other exceptions that are not an
  `Exception` are raised after the last file, in place of the results;
  ordinary ones are still ignored.
- `import sonara` no longer imports matplotlib; `sonara.display` loads on
  first use.
- Memory: loading no longer keeps spare copies of the audio. The peak working
  set on a 30-minute stereo 44.1 kHz file is 633 MB, down from 1541 MB.
- **Toolbox functions with other values than before:**
  - `onset_detect(backtrack=True)` goes back to the nearest minimum before the
    onset. It went to the lowest one, often many seconds earlier.
  - `onset_strength_method(method="phase")` maps the phase deviation onto half a
    turn around zero (Dixon 2006). The curve was about 2.5 times too high.
  - Rust `effects::pitch_shift` shifts in the asked direction, not the opposite
    one, and keeps the length.
  - `margin` of the Rust `hpss` functions has an effect. A margin of 1 gives the
    same values as before.
  - `cqt` and `vqt`, and with them `hybrid_cqt` and `pseudo_cqt`, filter the
    signal before they halve its rate and give every octave the same level: a
    tone of amplitude `a` reads `a / 4` (Brown 1991; Schörkhuber and Klapuri
    2010). High sounds appeared in low rows, and the level followed the length of
    the FFT. All values are smaller than before, and the phase now belongs to the
    centre of the frame.
  - `icqt` returns the signal that fits the transform best. It was about 35 dB too
    quiet and differed in shape. `griffinlim_cqt` gains with it.
  - `salience`, `interp_harmonics` and `f0_harmonics` no longer read the last bin
    for a harmonic above the spectrum.
  - `pcen` has the default `time_constant=0.4`, the value its other defaults were
    published with (Wang et al. 2017). It was `0.06`.
  - `plimit_intervals` returns a scale (Tenney's crystal growth), not twelve
    ratios next to 1.
  - `stream_with_resample` returns exactly the samples of `load`. At another rate
    they came 256 samples late and ended in the wrong place. The Rust
    `StreamResampler` drops its delay, and `flush` returns the whole rest.
  - Rust `tempogram_ratio` reads two and three times the tempo, not a half and a
    third.
  - Rust `poly_features` returns the coefficients of the least-squares polynomial,
    the highest power in row 0, up to order 7. It returned weighted means.
  - Rust `beat::plp` follows the pulse of the sound (Grosche and Müller 2009). It
    returned ones at a fixed step from frame 0.
  - Rust `reassigned_spectrogram` moves the energy to its centre in time and
    frequency (Flandrin, Auger and Chassande-Mottin 2002). It returned the
    ordinary spectrogram.
- **rubato 5.1.1** instead of 2.0.0. `resample` and `load` keep the time of signals
  under about 2000 samples; they came out late and cut. From 48000 to 44100 Hz one
  wrong sample, number 514, is gone. Everything else is unchanged to the bit.
- `istft` takes a spectrum with imaginary parts in its first or last row, such as
  the result of `phase_vocoder`, and returns exactly `length` samples. Past the
  end of the signal they are zeros.
- Rust `effects::time_stretch` no longer ends in a loud burst at low rates.
- `stft` raises `ValueError` for the pad modes `symmetric` and `linear_ramp`. It
  padded with zeros instead.
- `get_duration` and `get_samplerate` read every WAV file that `load` reads.
- `note_to_midi` reads `♯` and `♭`.
- **Wrong arguments of toolbox functions are ordinary errors.** `load`, `pyin`,
  `phase_vocoder`, `istft`, `cqt`, `vqt`, `icqt`, `hpcp`, `dissonance`,
  `chords_from_beats`, `chords_from_frames` and `stream_with_resample` raise
  `ValueError` where they ended in a `PanicException`, never returned, or gave a
  result without a meaning. `pyin`, and with it `melody_separate`, refuses an
  `fmax` above half the sample rate, `load` a negative `offset` or `duration`.
- `load` reads to the end of the file for an `offset` with an infinite or very
  large `duration`. `interval_to_fjs`, `hz_to_fjs` and `pythagorean_intervals`
  always return.
- Added missing `"fractional-known-miss"` handling in
  `bench/bpm-grid/check_wheel_real.py` and updated
  `bench/bpm-grid/extract_reference.py` (`PRESET["name"] = "all-features-mik-v2"`)
  to cover all features in `FEATURE_REGISTRY`.

### Performance

- **Audio decoding & planar channel pipeline (Stage 2):**
  - Replaced interleaved decoding with crate-private planar `DecodedChannels`,
    copying Symphonia's natively planar packets directly via
    `copy_to_slice_planar` through a 256 KiB buffered `MediaSource` and a cached
    metadata-free `Probe`.
  - Original-channel measures (`ebur128`, `true_peak_db`, `native_dynamics`,
    `stereo_field`) read contiguous stride-1 channel slices; mono mixing folds
    in place inside channel 0 without extra allocation.
  - Added chunked parallel FLAC packet decoding (`CODEC_ID_FLAC`) on single-file
    calls outside an active Rayon worker (`analyze_batch` stays sequential per
    worker to avoid oversubscription), merging planes and error counters in
    exact stream order: 7 real FLAC tracks drop from **2,859 ms** to
    **1,108 ms** (**2.58× faster**, bit-identical).
  - Native 240 KiB block WAV decoding reads 303 MiB of 16-bit stereo WAV in
    **329.4 ms** (**920 MiB/s**, 1.15× faster than Symphonia) and 412 MiB of
    mixed real 16/24-bit and float WAVs in **282.6 ms** vs **409.4 ms**
    Symphonia (1.45×) and **1,330.6 ms** former Hound (4.71×).
  - `get_duration` and `get_samplerate` count Symphonia packet frames on
    non-WAV files without allocating or converting a full-track PCM buffer.
- **Track analysis compute (Stage 1, Phases 1A–1C):**
  - Parallel per-channel `ebur128` with interleaved stereo fast path, cached
    `OnceLock` Blackman-sinc polyphase filter and strided block processing in
    `true_peak_db`, monotonic two-pointer scan in `native_dynamics`, single-pass
    `stereo_field` with `select_nth`, zero-copy/cached `rubato::Fft` plans, and
    parallelized `decimate_half`.
  - Per-worker `FrameScratch` reuse (`map_init`) and fixed-size mel columns in
    `frame_pass`, lock-free `FftCache` hits, branch-free `k = 31` sorting-network
    time median in `HpssStream`, single-pass block `frame_zero_crossing_rates`,
    cache-friendly MFCC and onset envelope loops, and process-wide shared
    `Arc<AnalysisTables>`.
  - Cached `OnceLock` filter power / FFT plans and parallel window accumulation
    in `sharpness` and `roughness`.
- **Toolbox compute & Python GIL release (Stage 1, Phase 1D):**
  - Cache-friendly 2-vector `viterbi` with transposed contiguous transitions and
    branchless default-step `dtw`; FFT-based CMNDF and banded Viterbi in `yin`,
    `pyin`, and `melody_separate` (with bounded harmonic mask); sliding-window
    parallel `median_filter_2d` in `hpss`; parallel dot-product `nn_filter`,
    `recurrence_matrix`, and `cross_similarity`; fixed `decompose_nmf`
    associativity; tiled `stft`/`istft`, sparse-row `cqt`/`chroma_stft`, and
    parallel `melspectrogram`, `onset_strength_method`, `hpcp`, and `dissonance`.
  - 34 heavy Python toolbox bindings (including `load`, `resample`, `stft`,
    `istft`, `cqt`/`vqt`, `yin`/`pyin`, `melspectrogram`, `mfcc`, `beat_track`,
    `hpcp`, `dissonance`, and `melody_separate`) now release the Python GIL via
    `py.detach` while executing in Rust.
- **Measured throughput (Intel Core i9-10900K 10C/20T, Windows x64, release
  `lto = "fat"`, Python 3.12, `sr=22050`):**
  - 15 real tracks (79.38 min: 7 FLAC, 5 WAV, 2 AIFF, 1 M4A, 44.1/48/96 kHz):
    `compact` **5.11 s** seq (down from 9.82 s, **1.92×**) / **1.21 s** batch
    (**3,950× RT**); `playlist` **6.18 s** seq (down from 11.11 s, **1.80×**) /
    **1.86 s** batch (**2,550× RT**); `full` **11.88 s** seq (down from
    16.36 s, **1.38×**) / **5.74 s** batch (**830× RT**).
  - Python toolbox vs `librosa`: `melspectrogram` 5 s **10.8×**, `mfcc` 5 s
    **8.1×**, `istft` 1 s **7.7×**, `chroma_stft` 1 s **6.8×**, `stft` 1 s
    **4.1×**, cold start (`import` + `stft` + `mel` + `mfcc`) **12.9×**
    (121 ms vs 1,562 ms).
  - Rust Criterion microbenchmarks (before vs after Stage 1): `cqt` 1 s 36 bins
    `9.61 ms` → **660 µs** (**14.6×**), `cqt` 5 s 84 bins `8.25 ms` →
    **2.79 ms** (**2.95×**), `dtw` 500×500 `1.23 ms` → **618 µs** (**2.00×**),
    `viterbi` 100×1000 `8.24 ms` → **4.34 ms** (**1.90×**), `istft` 5 s
    `806 µs` → **457 µs** (**1.76×**), `stft` 30 s `8.53 ms` → **5.83 ms**
    (**1.46×**).

## [0.3.7-bpm-precision-20261005] - 2026-10-05

Fork release of package `0.3.7` (tag `v0.3.7-bpm-precision-20261005`): the 0.3.7
rhythm features plus precise tempo and beat tracking. `ANALYSIS_SCHEMA_VERSION`
moves from `6` to `7`. `bpm`, `bpm_raw`, `beats` and `downbeats` keep their
meaning and units, and no field is added or removed, but stored schema-6 values
differ from a fresh run, and so do the fields derived from them. See
`docs/consumer-contract.md` (Schema 7).

### Changed (schema 7)

- **`bpm` and `bpm_raw` are the tempo of the tracked beats.** The period comes
  from a hierarchical consensus of beat pairs 32, 64 and 128 beats apart
  (±1 frame), measured on sub-frame beat positions (the vertex of the tracker's
  local score at each beat). The fractional autocorrelation peak stays as the
  fallback when fewer than 17 beats are tracked or the beat period deviates from
  it by more than 5%.
- **Integer tempos of steady tracks.** A track whose stronger beats stay on one
  constant grid over the whole track, where that grid also fits the nearest
  integer tempo, reports that integer; a track a few thousandths of a BPM off an
  integer reports the fraction.
- **Tempo level.** The selected autocorrelation level and up to five other ACF
  peaks with a beat period of at least 0.28 s are each tracked at their own
  tempo. Another level replaces the selected one only when its beats agree with
  the onsets clearly better, never an octave relative. When the chosen level
  keeps a fractional tempo and a polymetric relative (4/3, 3/2, 5/4 or the
  inverse) with nearly the same evidence keeps an integer one, the relative is
  reported. `bpm_min`/`bpm_max` play no part in the choice; they only fold the
  reported tempo.
- **Beats** are tracked on the onset envelope of the mel bins below 3.2 kHz, so
  they follow the kick and snare rather than off-beat hi-hats. The tempo
  estimate and `bpm_candidates` still come from the broadband envelope.
- **Onset timing.** The onset envelope is padded one frame less than librosa's,
  so `onset_frames`, `onset_strength_bands`, `beats` and `downbeats` sit one
  frame (about 23 ms) earlier, on the audible onset. The public
  `onset_strength_method` keeps librosa's padding.
- **`downbeats`** follow the kick: the bar phase is the one whose beats carry
  the most low-band (below 200 Hz) accent relative to the 200–800 Hz band,
  rather than the loudest broadband accent.
- **BPM ranges** may span one octave in Rekordbox's form
  (`bpm_max + 1 >= 2 * bpm_min`, e.g. 68–135); a tempo within 0.1% of an edge
  stays at that edge's octave.

### Changed (no schema bump)

- An explicit `features=[...]` request returns only the named groups plus the
  core signal scalars: the six spectral summaries no longer ride along with
  features that run the extended pass. Name them (`mfcc`, `chroma`, `contrast`,
  `bandwidth`, `rolloff`, `flatness`) if you relied on them. `valence` still
  returns the key it is derived from.
- `mood` computes `dissonance` for `mood_aggressive` whatever else is requested;
  stored values from requests without `dissonance` were lower by about
  0.002–0.005.
- `augment_analysis` writes `key`, `key_confidence` and `key_camelot` when it
  fills `valence`, as a fresh run does.
- The aggression model reads the range-free tempo and beats, so
  `aggression_score` no longer moves with the caller's BPM range.

### Fixed

- MP3 files with a large ID3v2 tag failed to decode when tags were not
  requested: the tag-less probe now skips leading ID3v2 tags.
- Strided NumPy input (for example `y[::2]`) panicked in the perceptual and
  spectral paths; such views are copied before slicing.
- Python: array arguments accept any numeric dtype (float64 is converted),
  every file argument accepts `os.PathLike`, and `sonara.feature` and the other
  extension submodules import directly (`from sonara.feature import tempo`).
- `analyze_batch` releases the GIL when no progress callback is given.
- `silence_offsets` checks the run length before subtracting (an underflow in
  debug builds).
- The `.pyi` stub matches the binding.
- `rhythmic_regularity` reports a non-zero confidence when the first meter
  wins, and JSON-revived `rhythmic_regularity_candidates` are accepted.
- The source distribution ships `vendor/hound-3.5.1`, which `[patch.crates-io]`
  requires, and the fidelity-map test finds retired upstream files with
  `--full-history`.

### Measured on real music

Bench: 2 × 1000 tracks (broken-beat and straight), Mixed In Key and Rekordbox as
validators, 1919 tracks where they agree on the tempo; Rust runner, no BPM range
unless stated.

- BPM within 0.1% of the validators: 99.95%. With the `v0.3.7-meteorburn.1`
  code it was 15.7% of the broken-beat and 24.9% of the straight tracks.
- Integer tempos (1605 tracks where both validators give the same integer):
  99.0% reported as exactly that integer. Fractional tempos (305 tracks): 11
  rounded to an integer.
- Tempo class errors (±3%): 0 of 1923 tracks.
- Octave equal to MIK: 99.48% without a range, 99.84% with 79–192 and 99.53%
  with 70–180; no track changed from the right octave to a wrong one during the
  precision work.
- Beats in phase with Beat This! on 95.7% of the straight tracks (63.1% with
  `v0.3.7-meteorburn.1`).
- 226 further tracks chosen from a DJ library by text search across genres and
  tempos, Beat This! as the judge: tempo class correct for 92.9% (89.8% before
  the precision work).

### Upgrading

- Records written with schema 6 must be re-analysed to get the new values;
  `augment_analysis` rejects them (`schema version mismatch`).
- `SIMILARITY_VERSION` stays `2` and `FINGERPRINT_VERSION` `1`. On tracks whose
  tempo level changed, `danceability`, `valence`, `mood_*`, `aggression_rhythm`
  and embedding components 35, 37, 42 and 47 move with the tempo.

## [0.3.7] - 2026-09-23

Two opt-in rhythm features, both additive: `ANALYSIS_SCHEMA_VERSION` remains
`6`, every 0.3.6 field keeps its meaning and range, and no default mode
(`compact`/`playlist`/`full`) computes either one, so stored 0.3.6 results stay
valid and existing callers are unaffected.

### Added

- **Multiband onset-strength timeline.** Opt-in through the Rust API,
  `features=["onset_bands"]`, and Python `onset_strength_bands`. The result
  carries `onset_strength_bands` (one onset-strength envelope per frequency
  band, each frame-aligned to `provenance.hop_length` / `sample_rate`) and
  `onset_band_edges_hz` describing the rows exactly. The fused analyzer reuses
  its existing log-mel spectrogram, so no second STFT is run; low-sample-rate
  defaults omit splits at or above Nyquist and splits that would leave an
  adjacent band without a mel center. In an `analyze_*` result the envelopes are
  plain lists (JSON-round-trippable); the standalone
  `sonara.onset_strength_bands()` returns a `float32` numpy array of shape
  `(n_bands, n_frames)`.
- **Rhythmic regularity.** Opt-in `rhythmic_regularity`: a deterministic DSP
  measure of how straight the percussive pattern sits *inside* the metric grid,
  with `rhythmic_regularity_label`, `rhythmic_regularity_confidence` and
  `rhythmic_regularity_candidates`. Beats are interpolated to a 16th tatum grid
  and bars are grouped into 4-bar windows; each window's cyclic metrical profile
  is gated on a variance-decomposition reliability test, and two normalized
  measures — Longuet-Higgins & Lee metrical alignment and sub-bar periodicity
  (whose complement is competing-pulse energy) — are combined with equal weight
  and aggregated across windows by evidence-weighted median, so a fill or a
  breakdown cannot decide a track. No model, no bundled artifact, no genre
  classification, and distinct from `grid_stability` (which measures drift *of*
  the grid, not the distribution of hits within it). Requesting it computes the
  onset bands and beat grid it reads without emitting them unless they are
  separately requested.
- `beat_concentration` and `beat_coverage` are computed and reported as
  diagnostics but **excluded from the score**: against manual labels the two
  "is the kick on the quarters" measures separate the classes at or near chance
  (AUC 0.469 and 0.603, against 0.829 and 0.882 for the two that are used),
  because the 93 ms analysis window cannot resolve which sixteenth a low-band
  attack occupies and because broken-beat house displaces the kick *within* the
  beat.

### Behavior

- `rhythmic_regularity` **abstains** on silence, ambient and drumless audio: the
  confidence is reported while the score, label and candidates are `None`
  together. Consumers must read `None` as "measured, could not tell" rather than
  "not computed", and key cache freshness on the presence of the *confidence* —
  see `docs/consumer-contract.md`. The confidence is evidence quality, never a
  class probability, and the two candidate scores are complementary DSP
  measurements (`r` and `1 - r`), not model posteriors.

### Validated on real music

- Measured on 145 manually labelled tracks (100 straight four-on-the-floor, 45
  broken-beat tech house at the same tempo — the hard case): ROC AUC 0.883,
  balanced accuracy 0.836 at the unchanged `0.5` boundary (straight 76%, broken
  91%). The equal-error threshold on those labels is 0.480, so the principled
  midpoint is already the right operating point and was never fitted.
- 15 of the broken-beat tracks were held out — supplied after the measure was
  final, with no overlap against the 30 used to choose components — and scored
  86.7% against 93.3% on the selection set, confirming the component choice did
  not overfit. The straight side has no fresh held-out set yet, and is where the
  remaining error sits.
- On an independent 148-track sample labelled only by library folder: AUC 0.715.
  Folder genre is not a rhythm label — broken-beat tech house is filed as house
  — so the manual labels decide where the two disagree. Limitations are recorded
  in the README.

### Fixed

- Feature-registry tripwire ordering under `--features aggression`: it placed
  `aggression` at a hard-coded index before `embedding`, so
  `test_feature_registry_validates_routes_and_canonicalizes` failed in every
  aggression-enabled build while the default `cargo test -p sonara` never ran
  it. The index is now derived from `embedding`'s position.
- `tests/python/test_onset_bands.py` was registered in the canonical runner but
  had no `__main__` driver, so it exited 0 without executing a single test. It
  now runs, and is routed through the fidelity map.

## [0.3.6-meteorburn.1] - 2026-09-16

- Merge upstream 0.3.6 while preserving the fork's history, BPM workbooks and exporter.
- Carry the verified local Symphonia 0.6.1 port, vendored Hound 3.5.1 RIFF-padding fix, WAV fallback and no-tag metadata-probe reduction.
- Publish the existing verified Windows x64/Python 3.10+ wheel. Its package version remains 0.3.6; the fork tag distinguishes the patched release.
- Retain upstream BPM behavior and the optional BPM-range API; no new BPM experiment is included.
- Restrict upstream PyPI publishing to the upstream repository. See [BUILD-METADATA.md](BUILD-METADATA.md) for verification and the unresolved upstream fidelity-gate coverage.

## [0.3.6] - 2026-08-17

### Validated on real music

The new timbre similarity profile was validated on a 210-track labeled set
(30 tracks per coarse style across 7 styles, at most 2 per artist, fresh
default-path embeddings): macro neighbor-precision@10 improves from 0.2124
(default profile) to 0.2310 (+0.019; paired stratified bootstrap 95% CI
[+0.005, +0.033]), with the largest gain in folk/country — the style-bleed
case the profile targets. The default profile is bit-identical to 0.3.5 and
its precision is pinned as a regression baseline. The default analysis path
is unchanged (criterion + wall-clock with an unchanged-path control bench:
held).

### Added

- **Per-feature analysis lane.** `augment_analysis(cached, features, ...)`
  computes named features onto an existing cached analysis instead of
  re-running the full pipeline: decode-free where the cached evidence allows
  (energy, danceability, key, key candidates, valence, acousticness, mood,
  vocalness, instrumentalness, tempo curve, embedding, and model-driven
  genre/vocalness), and a single targeted decode at the record's original
  sample rate for audio-bound features (aggression routes through its
  dedicated lane without the full extended pass). `can_augment` /
  `augment_blocker` report per-record augmentability, and
  `feature_dependencies()` publishes the declared per-feature dependency map
  (evidence class + required fields) that cache-freshness planners can rely
  on. Available from Rust and Python; analysis dicts round-trip back into the
  engine.
- **Selectable similarity weight profile.** `similarity(..., profile=)` and
  `embedding_distance(..., profile=)` accept `"default"` or `"timbre"`; the
  timbre profile re-weights the same stored 48-dim vector at distance time to
  emphasize spectral character over tempo/energy. Profiles are independently
  versioned (`SIMILARITY_PROFILES`); stored vectors and `SIMILARITY_VERSION`
  are unchanged, so no re-scan is needed.
- Analysis provenance now records the configured BPM detection range
  (`bpm_min`/`bpm_max`), additively — no schema version bump; existing cached
  records remain valid.
- An audio-free frozen similarity gate (91 pinned pairwise distances and 14
  neighbor orderings per profile) now runs as a mandatory routed CI check;
  the similarity fidelity domain is no longer blocked.

### Changed

- The consumer contract now documents per-feature freshness: additive fields
  and APIs ship without an `ANALYSIS_SCHEMA_VERSION` bump, and consumers
  should key freshness on field presence, per-feature model ids, and the
  dependency map rather than the whole-record version. The description of the
  stored similarity vector was corrected: it is unweighted; per-dimension
  weights apply at distance time.

## [0.3.5] - 2026-07-28

Release and CI infrastructure only. The analysis library is unchanged from
0.3.4; these wheels are functionally identical to that release.

### Fixed

- The release workflow no longer fails on pushes to `main` that are not
  releases. Its PyPI version check requested a redirecting URL and read the
  redirect as "this version is unpublished", so an already-published version
  was sent to PyPI again and rejected as a duplicate upload. The check now
  distinguishes published from unpublished explicitly, and stops the job on any
  answer it cannot interpret rather than attempting an upload.
- A failing test job no longer cancels the other platforms, which previously
  reported as failures without having run and hid whether a failure reproduced
  elsewhere.

### Changed

- The wheel and sdist build action now targets a supported Node runtime.

## [0.3.4] - 2026-07-25

### Validated on real music

On the frozen 117-track audit, the optimized aggression path produced
bit-identical scores, components, diagnostics, and generic analysis fields at
native, 22.05, 32, 44.1, and 48 kHz. Wall time improved at every requested
rate by 3.78% to 28.65%. On the bounded 21-track cold-file cohort, adding
aggression now costs 8.41%, down from 14.49%. A clean-worktree release gate
kept default compact analysis within 1.37% at 30 seconds.

### Added

- A representative opt-in cold-file Criterion benchmark covering dense audio,
  canonical and noncanonical rates, and short and 30-second inputs.

### Changed

- Canonical aggression analysis now extracts only model-required evidence and
  reuses per-worker DSP scratch and immutable cached tables.
- Concurrent file analysis avoids nested canonical parallelism while retaining
  deterministic results and outer-worker throughput.

### Fixed

- Fused 22.05 kHz file analysis no longer performs a duplicate canonical pass.
- Standalone canonical allocations fell by 99.68%, and fused 48 kHz
  allocations fell by 33.18%, without changing the public API or model output.

## [0.3.3] - 2026-07-24

### Validated on real music

On a frozen, directory-group-disjoint 117-track audit, file-based aggression
analysis is identical when requested at 22.05, 32, 44.1, or 48 kHz: 100% of
scores are within 0.03, maximum score and component deltas are zero, Spearman
is 1.0, all six anchors are exact, and none of 5,516 decisive pairs flips at
any rate. Caller-pre-resampled signal input remains a deliberately harsher
diagnostic: 97.15% is within 0.03 with minimum Spearman 0.9949, but one 44.1 kHz
round-trip reaches 0.0609 and flips one decisive pair. Default compact analysis
changed by +0.45%, -0.08%, and -1.50% at 1/5/30 seconds.

### Added

- Public aggression sample-rate metadata and cross-rate Rust/Python contract,
  semantic, fidelity, allocation, and performance coverage.

### Changed

- Aggression inference now runs in its trained 22.05 kHz feature domain while
  preserving caller-rate semantics for every generic analysis field.
- The optional aggression feature now uses FerricML 0.1.2 with default
  features disabled; the default dependency graph remains FerricML-free.
- The corrected aggression scale uses model version 3, a new model identity,
  and analysis schema 6 so persisted results cannot mix incompatible scales.

### Fixed

- File, batch, signal, standalone, and fused aggression routes no longer apply
  sample-rate-dependent feature definitions; file analysis derives both lanes
  from one native decode and avoids a lossy caller-rate round-trip.
- Canonical/native alternating analyses retain both feature-gated cache entries
  instead of rebuilding analysis tables for every track.

## [0.3.2] - 2026-07-24

### Validated on real music

A proposed aggression-model replacement was frozen and evaluated on a fresh,
directory-group-disjoint 117-track audit. Its rank point estimates improved
(Spearman 0.7522 to 0.8022; Kendall 0.5626 to 0.6039), but paired 95%
intervals included no improvement and MAE changed from 0.2681 to 0.2775,
crossing the preregistered non-inferiority margin. The candidate was therefore
rejected: the shipped v2 model, score semantics, and outputs remain
bit-identical. Focused 1/5/30-second aggression-path benchmarks changed by
-0.66%, +0.55%, and -1.38%; the default Rust dependency graph remains free of
the optional ML dependency.

### Changed

- The optional aggression feature now uses FerricML 0.1.1 with default
  features disabled, backed by explicit hosted feature tests and fixed-input
  model goldens.

### Fixed

- Removed duplicate Python stub declarations that hid the fused analyzer's
  `mode`, `features`, BPM-range, and model arguments from type checkers; the
  contract gate now rejects duplicate or narrowed analyzer signatures.

## [0.3.1] - 2026-07-23

### Validated on real music

On the fixed 80-pair development comparison set, the fused aggression analyzer
gets 52/64 decisive directions correct (81.3%), including 20/24 hard pairs
(83.3%), and 12/16 ties correct (75.0%). Its scalar rank reaches Spearman
0.8709 with MAE 0.0965; the weakest grouped fold remains at Spearman 0.7599.
Synthesized loudness-matched controls separate harsh from loud-clean audio by
0.4365, preserve rank under gain changes, and abstain on silence. Default
compact analysis remains within 1.93% of `main` across 1/5/30-second signals;
requested aggression adds 6.39–8.19% over the shared embedding analysis.

### Added

- A 39-feature fused aggression analyzer with Rust and Python signal, file,
  batch, and shared-pipeline APIs, plus support, forcefulness, harshness,
  tension, rhythm, and model-provenance outputs.
- Repository-owned semantic, artifact-integrity, physical-control, API-parity,
  and performance gates for the bundled aggression model.

### Changed

- Aggression analysis now reuses physical and perceptual evidence from the
  single fused audio pipeline; the retained 48D embedding scorer is explicitly
  the legacy v1 compatibility API.
- Pair-ranking thresholds and tie policy are no longer public analyzer API;
  consumers define their own product-level adjudication.
- Fidelity routing can retire a protected artifact only through an exact,
  content-hash-reviewed deletion.

### Fixed

- Removed application-specific research probes, fixtures, and provenance from
  the generic analyzer repository and release boundary.
- Kept compiled-but-unrequested aggression work out of the compact hot loop.

## [0.3.0] - 2026-07-22

### Validated on real music

On a locally held 32,890-track library, the learned aggression score ordered
the intended rough track above its dance control in 8/9 fixed comparisons,
with group means 0.5556 versus 0.5240. The legacy heuristic's top 20 was
dance-dominated; the learned score's top 20 included six intended heavy
tracks. Frozen artifact, signal/embedding parity, and routed fidelity gates
pass exactly. Default 30-second compact analysis changed by +0.68%, and fused
embedding plus aggression remained within 0.82% of embedding alone.

### Added

- An opt-in, versioned aggression score for Rust and Python, including scalar,
  signal, file, batch, fused-analysis, and cached-embedding APIs.
- Content-addressed model provenance and a validated embedded artifact behind
  the `aggression` Cargo feature; the default build remains dependency-free.
- Canonical repository workflow skills and exhaustive, fail-closed fidelity
  ownership for accuracy-sensitive paths.

### Changed

- Fused analysis now computes aggression from the existing similarity vector
  without a second decode, FFT, or spectrum pass.
- Python support now starts at 3.10 and ships `cp310-abi3` wheels, with the
  runtime floor derived and checked across metadata, bindings, and CI.

### Fixed

- Fidelity routing now derives committed and local changes from Git, rejects
  uncovered or blocked accuracy domains, and validates reviewed transitions by
  exact content hash.

## [0.2.9] - 2026-07-20

### Validated on real music

The bundled `sonara-vocalness-v2` model passes the frozen acceptance set
exactly (5/5 vocals above 0.35 and 6/6 controls below 0.35). On the broader
205-track labeled set it scores AUC 0.9477, with 6/96 vocal false negatives
and 19/109 instrumental false positives at that threshold. On disjoint data,
v1 to v2 AUC improves from 0.943011 to 0.947278 for fresh analysis and from
0.696583 to 0.864865 for cached embeddings.

### Added

- Linux x86_64, macOS x86_64 and arm64, and Windows x64 abi3 wheels, verified
  by native clean-install smoke tests alongside the sdist.
- A content-hash-pinned vocalness acceptance fixture and fail-closed fidelity
  routing for accuracy-sensitive changes.

### Changed

- Python validation now uses one canonical 11-script suite locally and on all
  CI platforms, with UTF-8 subprocess output on Windows.
- NumPy is now declared as a supported runtime dependency.

### Fixed

- Rust and Python model inference reject non-finite inputs, intermediates, and
  probabilities instead of allowing invalid values to escape.
- Public signal APIs reject non-finite samples and invalid parameter ranges;
  feature lookup rejects unknown and misspelled names.
- The bundled vocalness artifact is now the hash-gated v2 model in both Rust
  and Python.

## [0.2.8] - 2026-07-20

### Validated on real music

Before the fix, one unchanged track with three equally frequent chord labels
returned `A`, `Gm`, or `G#m` across five fresh processes. After the fix, a
seed-pinned 400-track commercial-library sample analyzed 400/400 without
error, found five tied predominant-chord cases, and selected the documented
lexicographically smallest winner in all five; every tonal sanity check
passed.

### Fixed

- `predominant_chord` now resolves equal top counts by lexicographically
  ascending label instead of process-randomized hash-map iteration.
  `ANALYSIS_SCHEMA_VERSION` is now 4 so persisted downstream analyses
  invalidate the potentially nondeterministic cached summary.
- Exact genre-model probability ties now select the lowest label index in
  Rust, matching NumPy's documented inference behavior.
- The real-music tonal gate now sorts its corpus before seeded sampling and
  uses explicit secondary label ordering in tied frequency reports.

## [0.2.7] - 2026-07-20

### Fixed
- MP3 loading now retries extension-confirmed streams with the MPEG audio
  reader when generic probing aborts on malformed ID3 text metadata or a false
  ADTS marker. Invalid metadata no longer hides decodable audio; fake MP3s
  remain rejected and failed recovery preserves the original probe diagnostic.

## [0.2.6] - 2026-07-20

### Added
- `sonara::vocal_model::bundled()`: Rust-native accessor for the validated
  vocalness model (`sonara-vocalness-v1`). The artifact is embedded in the
  crate at compile time (`sonara/models/vocalness_v1.json`, ~33 KB,
  dead-stripped when unused), so in-process Rust consumers no longer depend
  on the Python package data. Byte-identical to the Python
  `vocalness_model="bundled"` artifact (enforced by tests in both layers).
- `sonara.genre.train(model_id=...)` / `GenreModel(model_id=...)`: the Python
  genre trainer can now write the optional JSON `id`, making
  `provenance.genre_model_id` reachable for models trained the documented
  way. Omitting it keeps the previous JSON shape and provenance (backward
  compatible).

## [0.2.5] - 2026-07-20

### Validated on real music

**MP3 decode recovery** (35,898-file commercial library): a 2000-file random
sample contained 51 MP3s (2.6%) rejected wholesale by 0.2.4 with recoverable
packet-local errors (`invalid main_data offset`, `huffman decode overrun` —
damaged bit reservoirs); with packet-level recovery all 51 analyze
successfully, the representative file recovers 175.4 of 179.1 s (146 of 6862
packets skipped), and decode time on healthy files is unchanged (2.537 s vs
2.538 s over 25 files). **Vocalness model** (205-track curated labeled set,
disjoint from the 908-track training pool): the built-in contrast heuristic
scores AUC 0.63 with 53% of clearly-vocal tracks under a 0.35 curation
threshold (pop/folk/opera false-negative cluster); the bundled model scores
AUC 0.944 with 5% under the threshold, and the five downstream-reported false
negatives move from ≤ 0.12 to ≥ 0.95. Known model limitations: solo melodic
instrument leads (sax/guitar) can score vocal-high (17% of instrumental
controls ≥ 0.35); spoken narration scores low. Default-path speed held
(compact 1 s / 5 s / 30 s within historical envelopes; interleaved A/B
mixed-sign).

### Added
- Vocalness model socket: `AnalysisConfig::vocalness_model` /
  `vocalness_model=` (Python) loads a JSON MLP (genre-model format + required
  `id`, exactly two labels, one `"vocal"`); its calibrated P(vocal) overrides
  `vocalness` and `instrumentalness`.
- Bundled validated model `sonara-vocalness-v1`
  (`vocalness_model="bundled"`; ships as package data, ~33 KB).
- `sonara.vocal_model`: pure-numpy trainer (standardization folded into the
  first layer), `save`/`load`, `bundled_path()`.
- `AnalysisProvenance.genre_model_id` / `.vocalness_model_id` (additive; also
  in the Python provenance dict): model identity for downstream cache
  invalidation. `None` means the built-in paths produced the fields.
- Genre-model JSON format: optional `id` field (additive in format v1).

### Fixed
- MP3 decoding no longer fails an entire file on packet-local bitstream
  damage: recoverable `DecodeError` packets are skipped (decoder rebuilt on
  `ResetRequired`), with guardrails — non-empty all-finite PCM required, and
  a stream where nothing decodes still surfaces its first decode error.
  Fake/garbage MP3s still fail at probe, unchanged.

## [0.2.4] - 2026-07-17

### Validated on real music

All changes validated on labeled samples from a commercial library.
**Vocalness v2** (62-track probe set: 21 harsh-vocal metal, 23 clean-vocal
pop, 18 instrumental): the v1 heuristic was inverted on real music (pooled
AUC 0.29 — screamed metal scored lowest, solo sax/flute high); v2 scores
monotone harsh (0.92 mean) > clean (0.57) > instrumental (0.23), AUC 0.92;
acceptance tracks: Slipknot/Slayer 1.00, Kenny G/Galway 0.00. Known
ambiguous cases documented (sparse voice+piano ballads, voice-mimicking solo
violin). **Acousticness/danceability** (199-track distributions + 28 genre
anchors): electronic anchors now 0.11 mean acousticness (was 0.45), acoustic
anchors 0.71; danceability spreads to p5 0.20 / p95 0.90 (was p5 0.69).
**bpm_confidence** separates rhythmic from ambient/rubato material at
d=+1.07 (implausible ambient tempi score ~0.39, steady dance 0.83-0.90).

### Fixed

- **`vocalness`/`instrumentalness` inverted on real music.** v2 derives
  vocal presence from mid-band spectral contrast (voice and screams fill the
  0.8-5.6 kHz spectral valleys; clean solo instruments leave them deep)
  instead of tonality+modulation. Both features now require the extended
  pass. `vocal.rs` remains as a documented legacy pitched-melodic-content
  heuristic. **`ANALYSIS_SCHEMA_VERSION` → 3.**
- **`acousticness` and `danceability` were compressed rankers, not absolute
  scales** (floors of ~0.37 / ~0.39 baked into their normalizations).
  Recalibrated; rankings preserved (Spearman 0.97 / 1.00). Consumers with
  pre-0.2.4 cutoffs must re-derive them.

### Added

- **`bpm_confidence`** — always-present [0,1] trust signal for the tempo
  estimate (dominant ACF-peak strength + bpm/beat-rate agreement + onset
  density). Low values flag ambient/rubato material where BPM is unreliable.
- **`tags.original_year`** — original release year from ID3v2.4 `TDOR` /
  v2.3 `TORY` / Vorbis `ORIGINALDATE` (+ tolerant `TXXX:originalyear`-style
  raw keys). `tags.year` now reflects only the file/edition date — on
  reissues prefer `original_year` for era reasoning.

## [0.2.3] - 2026-07-17

### Validated on real music

The chroma fix was validated on a 100-track random sample from a commercial
library (seed-pinned, analyzed at both 22050 Hz and native 44.1 kHz): before,
native-rate key detection collapsed to "F major" on **72/100** tracks with
near-zero confidence; after, the native histogram matches the healthy 22050
spread (top key ≤ 16%), cross-rate key agreement on a 15-track spot set went
from 4/15 to **13/15**, and native F-major dropped to 1/15. A 400-track tonal
batch confirms chords/dissonance (separate HPCP path) unaffected: 400/400
analyzed, all sanity checks pass, flat key distribution (top key 9%).
Deterministic multi-rate regression tests (C-major cadence at
22050/44100/48000) now pin the behavior.

### Fixed

- **Chroma filterbank corrupted all chroma-derived output at sample rates
  above 22050** (key, key_candidates, key_camelot, valence, mood, tonnetz,
  embedding dims 13-25). Two librosa-parity gaps: the missing octave-domain
  Gaussian weighting let broadband energy above the 22050 Nyquist flood the
  chroma sum, and linear two-class bin assignment concentrated wide
  low-frequency bins arbitrarily. Both fixed to librosa 0.10 semantics.
  Chroma values change at every rate: **`ANALYSIS_SCHEMA_VERSION` → 2** and
  **`SIMILARITY_VERSION` → 2** (persisted analyses and stored embeddings
  should be re-generated). Known cost: extended-path (playlist/full) analysis
  +8-13%; the compact default path is unaffected.

### Added

- **Bring-your-own genre model** — `analyze_*(..., genre_model=<path>)` runs a
  user-trained classifier (JSON: softmax/ReLU layers over the versioned 48-dim
  similarity embedding) in pure Rust, populating `genre` + `genre_confidence`.
  Training is numpy-only: `sonara.genre.train(X, y)` → `.save(path)` — no
  PyTorch/ONNX/sklearn. Models carry `embedding_version` and fail fast on
  mismatch. sonara ships no model; the field stays `None` without one.
- **Core-side batch progress** — `analyze_batch_with(paths, sr, config,
  on_done)` for Rust consumers; the Python `progress=` callback now wraps it.

## [0.2.2] - 2026-07-16

### Added

- **File tag passthrough** — opt-in `features=["tags"]`: `analyze_file` /
  `analyze_batch` now surface the ID3v2/Vorbis metadata Symphonia already
  parses during decoding as a `tags` sub-dict (Rust: `tags: Option<TrackTags>`)
  with `title`, `artist`, `album`, `genre`, `year`, `track_no`. No second file
  parse needed downstream. Always absent for `analyze_signal`; the WAV fast
  path carries no tags. Zero cost when not requested.
- **Mood heuristics (v1)** — opt-in `features=["mood"]` populates
  `mood_happy`, `mood_aggressive`, `mood_relaxed`, `mood_sad` in `[0, 1]`:
  documented weighted-term heuristics over key mode, tempo, brightness,
  energy, onset density, and dissonance. Explicitly rough hints, not an ML
  classifier; `genre` remains reserved for a real ML tier.
- **Instrumentalness (v1)** — opt-in `features=["instrumentalness"]`: the
  inverse of the vocal-presence heuristic (`1 - vocalness`, clamped).
- **Batch progress** — `analyze_batch(..., progress=callable)` calls
  `progress(done, total)` after each file completes (completion order;
  results stay input-ordered). Callback exceptions never abort the batch.

## [0.2.1] - 2026-07-15

### Added

- **Analysis provenance** — every result now carries a `provenance` block
  (`schema_version`, effective `sample_rate`, `hop_length`, `mode`,
  `requested_features`), so persisted results are self-describing: frame
  indices convert to seconds as `frame * hop_length / sample_rate`, and
  stale records are detectable via `ANALYSIS_SCHEMA_VERSION`.
- **`chord_events`** — typed, time-spanned chords alongside `chord_sequence`:
  merged runs as `{label, start_sec, end_sec}`, contiguous and covering the
  track. Present whenever chords are computed.
- **Seconds helpers** (Rust) — `TrackAnalysis::frame_to_sec`, `beats_sec`,
  `onsets_sec`, `downbeats_sec`; `TrackAnalysis.print()` shows a Provenance
  line.

### Changed

- **`segments` is now a typed `SegmentEvent` struct** in the Rust API
  (previously a `(start_sec, end_sec, energy)` tuple). The Python dict shape
  is unchanged. Default-path performance verified unchanged (interleaved A/B,
  ≤0.4%).

### Validated on real music

All new features were validated against a 9,400-track commercial library
(60-track random sample + targeted cases): zero batch failures, BPM within
78-186, `energy_level` spreading across the full 1-10 range, fingerprint
separating a real library duplicate pair (0.69) and a gain-changed re-encode
(1.00) from unrelated tracks (0.01), and similarity ranking a same-artist
track #5 of 61 against random material.

### Changed

- **`analyze_batch` entries always carry `path`** — successful results now
  include their input path (failures already did), so consumers no longer
  need to zip results against the input list.
- **`energy_level` recalibrated to real music** — the 1-10 mapping now
  stretches the measured 0.25-0.60 mean-energy band of commercial libraries
  (was 0.30-0.85, which never produced levels above 6 on real tracks).
- **`vocalness` hardened** — a relative modulation-depth gate stops sustained
  chords/pads (whose envelope ripple is numerical, not syllabic) from scoring
  as vocal; per-frame flatness is now energy-weighted. Steady instrumental
  pads score < 0.3 (previously ~0.8); regression tests cover the failure cases.
- **`similarity()` rescaled for interpretability** — raw embedding distances on
  real music occupy a narrow band (~0.08-0.27), so `1 - distance` scored
  everything ~0.85. A calibrated linear stretch (`SIMILARITY_SCALE`, measured
  on a commercial library) now puts a median random pair at ~0.5 and close
  neighbors at 0.65+. The stretch is monotone, so nearest-neighbor rankings
  are unchanged; `distance()` still returns the raw value.
- **Segmentation threshold recalibrated** — the novelty peak threshold rose
  from `mean + 0.5·std` to `mean + 2·std` (named constant). On real pop the
  old threshold hit the 12-segment cap on most tracks; the new one centres at
  ~8 segments per 3-4 minute track with the cap binding <10%, while synthetic
  known-structure boundaries are still recovered. Accuracy-level tuning
  against annotated structure data remains future work.
- CI now runs all nine Python test suites (previously only `test_api.py`).

### Added — opt-in analysis features

All of the following are strictly **opt-in** via `features=[...]` — no default mode
(compact/playlist/full) computes them, and default-mode performance is unchanged
(verified before/after on a 3-minute track: compact ~37 ms, playlist ~72 ms, full ~517 ms).

- **Beat grid** (`features=["beatgrid"]`) — `grid_offset_sec` (first-beat anchor), `downbeats` (bar-starting beats, 4/4 by default or the detected time signature), and `grid_stability` (0-1 grid rigidity). Reuses tracked beats and onset envelope; ~0.2 ms opt-in cost.
- **Structure & energy** (`features=["structure"]`) — `energy_curve` (+`energy_curve_hop_sec`), novelty-based `segments` (contiguous `{start_sec, end_sec, energy}`), `intro_end_sec`/`outro_start_sec` heuristics, and a 1-10 `energy_level`. ~1 ms opt-in cost on a 3-minute track.
- **Similarity embedding** (`features=["embedding"]`) — versioned 48-dim normalized feature vector (`embedding` + `embedding_version`) built from timbre/harmony/rhythm/dynamics/tonal blocks, plus `sonara.similarity(a, b)` (weighted-Euclidean, 0-1) accepting results or raw vectors. No ML dependency; the field is designed so model-based embeddings can replace it behind the same version constant.
- **Acoustic fingerprint** (`features=["fingerprint"]`) — gain-invariant band-energy-difference fingerprint (base64 `fingerprint` + `fingerprint_version`, ~8 subprints/sec) and `sonara.fingerprint_match(a, b)` (0-1, alignment-searched) for duplicate detection across re-encodes. ~6 ms opt-in cost per 3-minute track.
- **Loudness/gain suite** (`features=["loudness"]`) — `true_peak_db` (4x oversampled, BS.1770-4), `replaygain_db` (gain to -18 LUFS), `loudness_curve` (short-term LUFS, 3 s/1 s), `loudness_momentary_max_db`, and `loudness_range_lu` (EBU R128 LRA). Existing `loudness_lufs`/`dynamic_range_db` unchanged.
- **Silence offsets** (`features=["silence"]`) — `leading_silence_sec`/`trailing_silence_sec` at -60 dBFS with click-proof hysteresis, from already-computed frame RMS.
- **Key candidates** (`features=["key_candidates"]`) — top-3 `(key, camelot, score)` list mirroring `bpm_candidates`; first entry always matches `key`.
- **Vocal presence** (`features=["vocalness"]`) — documented 0-1 heuristic (vocal-band energy ratio, tonality, 4-8 Hz syllabic modulation via an O(n) band-pass biquad). ~1.4 ms opt-in cost.

### Added

- **Optional BPM range** — `bpm_min` / `bpm_max` parameters on `analyze_file` / `analyze_signal` / `analyze_batch` (and `AnalysisConfig`). When both are set, detected tempos outside the range are deterministically doubled/halved into it (e.g. a house/techno project range of 79–192). `bpm_max` must be at least `2 * bpm_min`.
- **Tempo candidates in results** — new `bpm_raw` (selected tempo before range alignment) and `bpm_candidates` (top-5 `(bpm, score)` pairs) fields in all modes, so downstream apps can apply their own octave-disambiguation policy. Exposed in Rust via `beat_track_detailed()` returning a `TempoEstimate`.
- **Camelot wheel notation** — new `key_camelot` field (e.g. A minor → `8A`, C major → `8B`) alongside `key` in playlist/full modes, for harmonic mixing workflows.
- **Structured per-file batch errors** — `analyze_batch` now always returns one entry per input path in order; a file that fails to decode yields `{path, error, error_kind}` (`io`, `decode`, `unsupported_format`, …) instead of aborting the whole batch. New `TrackAnalysis.failed` property.
- **Accuracy regression harness** — `sonara/tests/bpm_accuracy.rs` (synthetic ground-truth suite: 15 tempos × 3 patterns, octave-error and drift metrics with hard-asserted thresholds) and `sonara/examples/accuracy_eval.rs` (CSV-driven evaluator for labeled corpora with worst-offenders table).
- **Contribution infrastructure** — `CONTRIBUTING.md`, issue templates, and PR template; detection changes now require accuracy evidence.

### Fixed

- **Half-BPM octave errors** — tempo estimation now collects all ACF candidates and lifts a well-supported 2x/1.5x metrical multiple when the raw pick is suspiciously low. Fixes the classic electronic-music failure where ~126–140 BPM tracks were reported at half tempo. Synthetic-suite octave errors at 126/140 BPM eliminated across all test patterns.
- **1–3 BPM quantization drift** — ACF peak selection now uses parabolic (fractional-lag) interpolation instead of integer lags. Synthetic-suite median absolute error dropped from 0.90 to 0.27 BPM.
- **Degenerate onset envelopes** — flat/silent onset envelopes now fall back to `start_bpm` with no beats instead of producing arbitrary output.

### Known limitations

- 192 BPM material can still be halved to ~96 (outside the metrical-lift tiers); use a `bpm_min`/`bpm_max` range whose floor excludes ~96 to rescue it.
- The metrical lift can double genuinely slow (60–70 BPM) tracks that have dense offbeat hats; a `bpm_max` bound disambiguates. Beat-grid regularity scoring across candidates is the planned principled fix. Both cases are tracked as `#[ignore]`d tests in the accuracy suite.

## [0.1.8] - 2026-07-03

### Added

- Add optional BPM range parameters (`bpm_min`, `bpm_max`) to analysis and beat-tracking APIs. Values outside the configured range are doubled or halved by octaves.
- Document how host applications should pass `bpm_min` and `bpm_max` through `analyze_file`, `analyze_signal`, or `beat_track` when they want project-level BPM range alignment. The feature is opt-in; installing `0.1.8` does not enable range alignment unless the caller passes both parameters. The documented `79.0` / `192.0` example comes from the Mixed In Key reference/settings used for the BPM benchmark; callers can choose different values for other project ranges.
- Add a labeled HIGH/LOW BPM benchmark workbook for investigating non-x2 BPM drift against Mixed In Key.
- Document fork-specific BPM behavior compared with upstream `v0.1.7`.

### Fixed

- Improve tempo candidate selection for tracks where upstream `v0.1.7` could report roughly half of the target BPM shown by DJ library tools.
- Refine BPM autocorrelation peak selection with fractional/parabolic lag interpolation, reducing the 1–3 BPM quantization drift seen in HIGH/LOW near-miss benchmark rows.

### Validation

- On the first 1000 labeled x2 benchmark rows, current optimized logic produced 998 successful analyses, 2 decode errors, and 1 remaining x2-like result before BPM range alignment. Applying the 79–192 BPM range reduced x2-like results to 0 in those 998 successful analyses.

## [0.1.6] - 2026-04-14

### Added

- **Tonal analysis module** (`tonal.rs`) — HPCP, chord detection, and sensory dissonance.
  - `hpcp()` — Harmonic Pitch Class Profile with spectral peak detection and harmonic weighting (Gomez 2006).
  - `chords_from_beats()` / `chords_from_frames()` — chord recognition via template correlation against 24 major/minor profiles.
  - `chord_descriptors()` — predominant chord, chord change rate, unique chord count.
  - `dissonance()` / `dissonance_from_peaks()` — Sethares (1998) Plomp-Levelt sensory dissonance model.
- **Playlist pipeline integration** — new `TrackAnalysis` fields: `chord_sequence`, `chord_change_rate`, `predominant_chord`, `dissonance`, `embedding` (placeholder for future ONNX).
- **Python bindings** for all tonal functions.

### Performance (9x pipeline speedup)

- **Fused all post-loop features into the per-frame FFT pass** — spectral contrast, HPCP, and dissonance now compute inline during FFT processing. Eliminated the 32MB power spectrum matrix and 3 post-loop passes with cold cache misses.
- **Pre-computed DCT matrix for MFCCs** — replaced 12.9M `cos()` calls with a cached (13, 128) coefficient matrix. ~100x faster for this stage.
- **Compute magnitude once per frame** — `sqrt(power)` was called 4x per bin in extended mode. Now computed once and reused for centroid, bandwidth, rolloff, and contrast.
- **Sparse chroma filterbank** — applied same sparse representation as mel, reducing 95M multiply-adds to ~5M.
- **Partial sort for spectral contrast** — `select_nth_unstable` (O(n)) instead of full `sort` (O(n log n)) for percentile finding.
- **Moved time_signature/tempo_curve to Full mode** — metrogram (O(n^3)) was costing 445ms; now only computed in Full mode or when explicitly requested.
- **Result**: Playlist mode 726ms → 80ms for a 3-minute track. Per 10s track: ~4ms.

### Fixed

- **Beat tracking DP** — removed erroneous `score_thresh` gate in the forward pass that broke backtracking chains on real music (only 1 beat detected). Now matches the original Ellis 2007 algorithm.

### Changed

- **Removed `accurate` flag** — all features now always use their most accurate algorithms (proper chroma filterbank, log-spaced spectral contrast, top-N peak detection). The DFA danceability function remains available standalone as `perceptual::danceability_dfa()`.

## [0.1.5] - 2026-04-14

### Fixed

- **Key detection C minor bias eliminated** — replaced mel-to-chroma approximation with proper chroma filterbank (`filters::chroma()`) in all analysis modes. C minor dropped from 39% to 5.5% on a 200-song test. The mel approximation had two flaws: frequencies below C0 defaulted to bin 0 (C), and mel bands were too wide to resolve semitones accurately.
- **Spectral contrast accuracy** — now always uses proper log-spaced frequency bands on the magnitude spectrum instead of the mel sub-band approximation. Removed the separate `accurate` vs fast branch.
- **Key profiles upgraded** — switched from Krumhansl (1990, classical-biased) to Temperley MIREX 2005 profiles (corpus-derived, better for popular music).
- **Energy scaling improved** — expanded RMS normalization range from 0.4 to 0.5, onset density ceiling from 8 to 10, reduced sigmoid steepness from 5.0 to 4.0 with shifted center (0.5 → 0.45). Energy floor raised from 0.007 to 0.14 on quiet music.
- **Python test dtype** — fixed `test_api.py` and benchmarks to use `np.float32` arrays (was `np.float64`), matching the f32 Rust bindings.

### Changed

- **`accurate` flag simplified** — now only controls danceability (heuristic vs DFA). Chroma and spectral contrast are always computed with the accurate method since the cost is negligible.
- Playlist mode stores full power spectrogram per frame for chroma filterbank projection and proper spectral contrast.

## [0.1.4] - 2026-04-14

### Performance

- **Switch to f32 precision** — halves memory bandwidth across the entire pipeline; eliminates f32-to-f64 conversion during MP3 decode (Symphonia decodes to f32 natively). Standard practice for audio processing libraries.
- **Parallelize fused analysis loop** — per-frame FFT + mel + centroid computation now uses rayon when frame count exceeds 32. Thread-local FFT caches avoid lock contention.
- **Fast-path 2:1 decimation** — 31-tap half-band FIR filter for the common 44100-to-22050 Hz case, replacing full sinc resampling (~20x faster for this ratio).
- **Pre-computed ln() table in beat DP** — eliminates transcendental function calls in the beat tracking inner loop.
- **Mel filterbank caching** — thread-local cache avoids recomputing the mel filterbank across batch calls with the same parameters.

### Added

- **Analysis modes**: new `mode` parameter (`compact`, `playlist`, `full`) replaces the old boolean flags. Cleaner API with preset configurations.
- **`accurate` flag**: trades speed for precision on chroma (filterbank vs mel-approx), spectral contrast (log-spaced bands vs mel sub-bands), and danceability (DFA vs heuristic).
- **Custom feature selection**: `features=["bpm", "energy", "key"]` parameter to cherry-pick specific features regardless of mode.
- **LUFS loudness** (`loudness_lufs`): integrated loudness per ITU-R BS.1770-4 / EBU R128 standard, computed via K-weighting filter. Added to compact set (always computed).
- **Energy** (0-1): perceptual intensity from RMS, spectral centroid, onset density, bandwidth.
- **Danceability** (0-1): heuristic from beat regularity + tempo + onsets (fast), or Detrended Fluctuation Analysis per Streich & Herrera 2005 (accurate).
- **Key detection**: Krumhansl-Schmuckler algorithm with Pearson correlation against major/minor profiles, returns key + mode + confidence.
- **Valence** (0-1): heuristic mood from key mode + tempo + brightness.
- **Acousticness** (0-1): heuristic from spectral flatness + rolloff + onset density.
- **Spectral features in fused pipeline**: bandwidth, rolloff, flatness computed per-frame alongside existing centroid/RMS with minimal overhead.
- **MFCCs**: 13-coefficient mean via DCT-II of log mel spectrogram.
- **Chroma**: mel-approximated (fast) or chroma filterbank (accurate) pitch class distribution.
- **Spectral contrast**: mel sub-band (fast) or log-spaced frequency band (accurate) peak-valley ratios.
- **Tier 3 placeholders**: `mood_happy`, `mood_aggressive`, `mood_relaxed`, `mood_sad`, `instrumentalness`, `genre` fields reserved for future ML models.
- New `perceptual.rs` module with all perceptual computation logic.
- Analysis benchmarks (`bench_analyze.rs`) for compact, playlist, and playlist+accurate modes.
- Accuracy test suite (`tests/accuracy.rs`) with 33 tests validating feature correctness.

### Changed

- **Python API**: `analyze_file`, `analyze_signal`, `analyze_batch` now accept `mode`, `accurate`, and `features` keyword arguments.
- **NumPy dtype**: all arrays are now `float32` / `complex64` (was `float64` / `complex128`).
- **RMS computation**: fixed to use time-domain calculation instead of windowed FFT (which underestimated by the Hann window power factor).

## [0.1.3] - 2026-04-14

### Performance

- Switch all computation from f64 to f32 precision.
- Parallelize the fused analysis loop with rayon for frames >= 32.
- Add fast-path half-band FIR decimation for 44100->22050 Hz resampling.
- Pre-compute ln() lookup table in beat tracking DP.
- Add thread-local mel filterbank cache for batch processing.

### Changed

- Replaced release workflow with CI workflow.
- Bumped version to 0.1.3.

## [0.1.2] - 2026-04-14

### Changed

- Rename project from **canora** to **sonara** across all crates, Python modules, imports, CI, and documentation.
- Rename `canora/` crate directory to `sonara/`, `canora-python/` to `sonara-python/`.
- Rename Python package from `canora` to `sonara` (including `canora.display` to `sonara.display`).
- Update all internal error types from `CanoraError` to `SonaraError`.
- Update README, examples, and benchmark scripts for the new name.

## [0.1.1] - 2026-04-14

### Fixed

- Remove unused imports (`std::f64::consts::PI`, `canora::core::convert`) causing warnings.
- Fix conditional import of `ndarray::s` (only needed in test cfg).
- Update rubato resampler API from deprecated `FftFixedInOut` to new `Fft` + `SequentialSliceOfVecs` API.
- Fix dependency resolution issues in `Cargo.toml` (workspace dependencies).
- Add `#![allow(non_snake_case)]` for Python binding parameter names.
- Fix `display.py` import paths and formatting.
- Fix license field in `pyproject.toml`.
- CI workflow fixes for cross-platform builds.

## [0.1.0] - 2026-04-13

### Added

- Initial release as **canora**.
- Pure Rust core library with 214 functions across 22 source files.
- PyO3 Python bindings with numpy zero-copy interop.
- 92 audio analysis functions: STFT/ISTFT, mel spectrogram, MFCC, chroma, beat tracking, onset detection, pitch estimation (YIN/pYIN), CQT/VQT/hybrid CQT/pseudo CQT, Griffin-Lim, and more.
- Fused single-pass FFT pipeline with sparse mel projection (~97% sparsity).
- Rayon-based parallel batch file analysis and parallel STFT.
- Audio I/O via Symphonia (MP3, FLAC, OGG) and hound (WAV).
- High-quality resampling via rubato (sinc interpolation).
- BLAS acceleration support (Apple Accelerate, OpenBLAS).
- Display module with `specshow` for matplotlib-based visualization.
- Criterion benchmarks for STFT, CQT, sequence, and utilities.
- Full conversion suite: Hz/mel/MIDI/note/octave/svara, frequency weighting (A/B/C/D/Z), frame/time/sample conversions.
- Effects: time stretch, pitch shift, trim, split, preemphasis/deemphasis.
- Notation: key_to_notes, key_to_degrees, Indian music notation (mela/thaat/svara).
- CI/CD workflows for testing and PyPI release.
