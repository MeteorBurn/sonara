# Result fields

Every key an analysis record can hold: its type, unit, guaranteed range and the conditions under which
it is absent or `None`. The names are those of the Python result. How a value is computed is described
in the method pages linked from each section.

## How to read this reference

### Absent, `None`, value

| State | Meaning |
|---|---|
| Key absent | The feature was not requested, or its section lists a condition under "Absent when" |
| Key present, value `None` | The feature ran, but the value cannot be decided for this input |
| Key present, value set | A measurement, or one of the sentinels listed in the section |

Only four keys can be `None`: `tuning_offset_cents`, `four_bar_starts`, `rhythm_level_double_ratio` and
`rhythm_level_one_and_half_ratio`. The `strength` inside a `segments` entry can be `None` too.

A missing key does not by itself say whether the feature ran.
[Per-feature freshness](consumer-contract.md#per-feature-freshness) lists the key that tells, or where to
look in `provenance`.

Many values fall back to a number or a label instead of `None` when there is nothing to measure, for
example `0.0`, `-70.0`, `120.0`, `"C major"` or `"N/A"`. Each section names its sentinels.

### Types

Values are plain `int`, `float`, `str`, `list`, `tuple` and `dict`. Floats are stored in single
precision, except `beat_times_sec`. The entries of `bpm_candidates` and `key_candidates` are tuples; a JSON
round trip turns them into lists, which [`augment_analysis`](python-api.md#augmenting-a-stored-record)
accepts.

"Range" is what the code guarantees, up to rounding of the last digits, not what is typical for music.
"Unbounded" means that no limit is applied.

### Two signals

- **Analysis signal**: the mono mix (arithmetic mean of the channels) at the analysis rate,
  `provenance["sample_rate"]`. Every value comes from it unless its section says otherwise.
- **Input channels**: the original channels at the native rate, `native_sample_rate`. Loudness, dynamics
  and the stereo field are measured here, before the mix, and so are the beats of a grid preset other than
  `sonara`. The `aggression` values use the mono mix at the native rate. So does the loudness of an input
  with 7 or more channels; with 6 channels the LFE is left out.

Two channels that cancel each other give a silent mono mix. Such an input has normal loudness, dynamics,
envelope and stereo values, and the silence sentinels in everything computed from the mono mix.

### Time bases

| Keys | Unit | Position |
|---|---|---|
| `beats`, `onset_frames`, `downbeats`, `four_bar_starts` | frame index | `frame * hop_length / sample_rate` seconds, both from `provenance` |
| `*_sec` keys, `chord_events`, `segments` | seconds | from the start of the signal |
| `amplitude_envelope` | own grid | value `k` is centred at `k * amplitude_envelope_hop_sec` |
| `loudness_curve` | own grid | value `k` covers the 3 s that start at second `k` |
| `tempo_curve` | per beat interval | value `i` covers `beats[i]` to `beats[i + 1]` |
| `chord_sequence` | per beat window | see [`chords`](#chords) |

The analysis frame is 2048 samples with a hop of 512. Frame `t` is centred at sample `t * 512`; the signal
is padded with zeros at both ends. A signal of `N` samples has `1 + N // 512` frames.

```python
import sonara

record = sonara.analyze_file("track.wav", mode="full")
prov = record["provenance"]
seconds_per_frame = prov["hop_length"] / prov["sample_rate"]
onset_times = [frame * seconds_per_frame for frame in record["onset_frames"]]
beat_times = record["beat_times_sec"]  # already in seconds, not rounded to frames
```

Frame indices are valid only at the record's own `provenance["sample_rate"]`. A beat or onset at the very
end can have the index `1 + N // 512`, one past the last frame, so its time can exceed `duration_sec` by up
to one hop. Limit the index before you use it to address your own frame array.

### Frame statistics

Keys with these suffixes describe the per-frame values behind the matching `_mean`:

| Suffix | Meaning |
|---|---|
| `_std` | population standard deviation |
| `_delta_mean` | mean absolute difference between consecutive frames, in the base unit per hop |
| `_iqr` | 75th minus 25th percentile |
| `_p10`, `_p90` | 10th and 90th percentile, linear interpolation |

They cover all frames, silence included, except for `flatness` and `contrast`, which use only the sounding
frames (see [`flatness`](#flatness)). Method: [Frame statistics](methods/tonal-spectral.md#frame-statistics).

## Always present

Every successful analysis returns these 27 keys, whatever the mode and the `features` list.

| Key | Described in |
|---|---|
| `provenance`, `duration_sec`, `native_sample_rate`, `native_channels`, `loudness_lufs` | below |
| `bpm`, `bpm_raw`, `bpm_confidence`, `bpm_candidates` | [`bpm`](#bpm) |
| `beats`, `n_beats` | [`beats`](#beats) |
| `onset_frames` | [`onsets`](#onsets) |
| `onset_density` | [`onset_density`](#onset_density) |
| `rms_mean`, `rms_max`, `rms_std`, `rms_delta_mean`, `rms_iqr`, `rms_p10`, `rms_p90` | [`rms`](#rms) |
| `dynamic_range_db` | [`dynamic_range`](#dynamic_range) |
| `spectral_centroid_mean`, `spectral_centroid_std`, `spectral_centroid_delta_mean`, `spectral_centroid_iqr` | [`centroid`](#centroid) |
| `zero_crossing_rate`, `zero_crossing_rate_std` | [`zcr`](#zcr) |

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `duration_sec` | float | seconds, > 0 | Length of the analysis signal |
| `native_sample_rate` | int | Hz, > 0 | Rate of the input channels: the file's own rate, or `sr` of `analyze_signal` |
| `native_channels` | int | >= 1 | Number of input channels |
| `loudness_lufs` | float | LUFS, >= -70, no upper limit | Gated integrated loudness of the input channels |
| `provenance` | dict | see next table | How the record was made |

`loudness_lufs` is `-70.0` when no integrated loudness is defined: silence in what is measured (the
channels without the LFE, or the mono mix from 7 channels up), a signal shorter than 400 ms, or nothing
above the absolute gate. Method:
[Loudness](methods/loudness-structure-similarity.md#loudness).

Entries returned by `analyze_batch` also carry `path` (str), the input path. `analyze_file` and
`analyze_signal` do not add it.

### `provenance`

| Inner key | Type | Present | Meaning |
|---|---|---|---|
| `schema_version` | int | always | Compare with `sonara.ANALYSIS_SCHEMA_VERSION` before reusing a stored record |
| `sample_rate` | int | always | Analysis rate in Hz, after resampling |
| `hop_length` | int | always | Hop of the analysis frames in samples, 512 |
| `mode` | str | always | `"compact"`, `"playlist"` or `"full"` as passed; it did not select anything if `requested_features` is present |
| `requested_features` | list of str | only if `features` was passed | Feature names in lower case, sorted, without duplicates; an empty list stays empty |
| `bpm_min`, `bpm_max` | float | only if the range was passed | The [tempo range](python-api.md#tempo-range) |
| `grid_mode` | str | always | One of `sonara.GRID_MODES`: the algorithm behind `bpm` and `beats` |

What a schema version covers: [Versions of stored results](architecture.md#versions-of-stored-results).

## `bpm`

Tempo of the track. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `bpm` | float | BPM; 30 to 320 with `grid_mode="sonara"` | Tempo after folding by octaves into `bpm_min`..`bpm_max`, if given |
| `bpm_raw` | float | BPM, > 0 | The same tempo before folding |
| `bpm_confidence` | float | 0 to 1 | Trust signal from tempo peak strength, agreement with the beat rate and onset density; not a probability |
| `bpm_candidates` | list of 0 to 5 `(bpm, score)` tuples | BPM 30 to 300; score unbounded | Strongest tempo lags of the onset envelope, best score first |

Notes:

- An empty `bpm_candidates` means that no tempo was estimated from the onset envelope. With
  `grid_mode="sonara"`, `bpm` and `bpm_raw` are then the placeholder `120.0`. The placeholder is not folded
  into the tempo range.
- `bpm_candidates` are neither folded nor affected by the grid preset. Neighbouring entries can belong to
  one peak, and the first entry need not match `bpm` or an octave of it.
- With another grid preset, `bpm` and `bpm_raw` are that preset's tempo and are not limited to 30..320. If
  the preset finds no beats, they are the values of the `sonara` tracker. A preset may fold into a default
  range that `provenance` does not record; see [Grid presets](methods/rhythm.md#grid-presets).
- A one-octave range can leave a halved tempo slightly below `bpm_min`.

Method: [Tempo](methods/rhythm.md#tempo).

## `beats`

Positions of the beats. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `beats` | list of int | frame index, >= 0, ascending | One entry per beat, rounded to a frame |
| `n_beats` | int | >= 0 | Length of `beats` |

The list is empty when no beat was found, for example on silence. For times that are not rounded to
frames use `beat_times_sec` of [`beatgrid`](#beatgrid). Method: [Beats](methods/rhythm.md#beats).

## `onsets`

Positions of note and drum onsets. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `onset_frames` | list of int | frame index, >= 0, ascending | One entry per detected onset; empty if there is none |

Method: [Onsets](methods/rhythm.md#onsets).

## `rms`

Level of the analysis signal per frame. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `rms_mean` | float | linear amplitude, >= 0 | Mean of the frame RMS |
| `rms_max` | float | linear amplitude, >= 0 | Largest frame RMS |
| `rms_std`, `rms_delta_mean`, `rms_iqr`, `rms_p10`, `rms_p90` | float | linear amplitude, >= 0 | [Frame statistics](#frame-statistics) |

Full scale is 1. Samples beyond full scale can push the values above 1. The first and last frames include
the zero padding. All values are `0.0` on digital silence. Method:
[Dynamics](methods/loudness-structure-similarity.md#dynamics).

## `dynamic_range`

Spread of the frame level. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `dynamic_range_db` | float | dB, >= 0, unbounded | 95th over 5th percentile of the frame RMS |

Frames with an RMS of `1e-10` or less are left out. The value is `0.0` when ten or fewer frames remain
(silence, or less than about a quarter of a second at 22050 Hz). It is not the loudness range of EBU Tech
3342; that is `loudness_range_lu` in [`loudness`](#loudness). Method:
[Dynamics](methods/loudness-structure-similarity.md#dynamics).

## `centroid`

Centre of mass of the magnitude spectrum. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `spectral_centroid_mean` | float | Hz, 0 to `sample_rate / 2` | Mean over all frames |
| `spectral_centroid_std`, `spectral_centroid_delta_mean`, `spectral_centroid_iqr` | float | Hz, >= 0 | [Frame statistics](#frame-statistics) |

A frame of digital silence counts as `0.0` Hz and lowers the mean. Method:
[Spectral features](methods/tonal-spectral.md#spectral-features).

## `zcr`

Zero-crossing rate. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `zero_crossing_rate` | float | crossings per sample, 0 to 1 | Rate over the whole analysis signal, not a mean of frames |
| `zero_crossing_rate_std` | float | crossings per sample, 0 to 0.5 | Standard deviation of the rate per frame |

Method: [Spectral features](methods/tonal-spectral.md#spectral-features).

## `onset_density`

Number of onsets per second. Returned by every request.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `onset_density` | float | onsets per second, >= 0 | `len(onset_frames) / duration_sec` |

Method: [Onsets](methods/rhythm.md#onsets).

## `bandwidth`

Spread of the magnitude spectrum around the centroid. Modes: `playlist`, `full`; also returned by a
request for [`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `spectral_bandwidth_mean` | float | Hz, 0 to `sample_rate / 4` | Mean over all frames |
| `spectral_bandwidth_std`, `spectral_bandwidth_delta_mean` | float | Hz, >= 0 | [Frame statistics](#frame-statistics) |

A frame of digital silence counts as `0.0`. Method:
[Spectral features](methods/tonal-spectral.md#spectral-features).

## `rolloff`

Frequency below which 85 % of the summed magnitude lies. Modes: `playlist`, `full`; also returned by a
request for [`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `spectral_rolloff_mean` | float | Hz, 0 to `sample_rate / 2` | Mean over all frames |
| `spectral_rolloff_p10`, `spectral_rolloff_p90` | float | Hz, 0 to `sample_rate / 2` | 10th and 90th percentile |
| `spectral_rolloff_std` | float | Hz, >= 0 | Standard deviation |

A frame of digital silence counts as `0.0`. Method:
[Spectral features](methods/tonal-spectral.md#spectral-features).

## `flatness`

How noise-like the power spectrum is: near 0 for tones, higher for noise. Modes: `playlist`, `full`; also
returned by a request for [`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `spectral_flatness_mean` | float | 0 to 1 | Mean over the sounding frames |
| `spectral_flatness_p10`, `spectral_flatness_p90` | float | 0 to 1 | 10th and 90th percentile over the sounding frames |
| `spectral_flatness_std`, `spectral_flatness_iqr` | float | 0 to 1 | [Frame statistics](#frame-statistics) over the sounding frames |

A frame is sounding when its RMS is above zero and within 60 dB of the loudest frame. All values are
`0.0` when no frame is sounding. Method:
[Spectral features](methods/tonal-spectral.md#spectral-features).

## `contrast`

Distance between spectral peaks and valleys per frequency band. Modes: `playlist`, `full`; also returned by
a request for [`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `spectral_contrast_mean` | list of 7 float | see below | Mean over the sounding frames |
| `spectral_contrast_std` | list of 7 float | same units, >= 0 | Standard deviation over the sounding frames |

Entries `0` to `5` are contrast bands, spaced evenly on a log scale from 200 Hz to half the analysis rate.
Each is `log10(peak) - log10(valley)` of the magnitudes: >= 0, multiply by 20 for dB. At 22050 Hz the band
edges are about 200, 390, 761, 1485, 2897, 5651 and 11025 Hz.

Entry `6` is not a contrast. It is the `log10` of the mean magnitude, >= -10, and depends on the level of
the signal.

All 14 values are `0.0` when no frame is sounding (as defined in [`flatness`](#flatness)). Method:
[Spectral features](methods/tonal-spectral.md#spectral-features).

## `mfcc`

Mel-frequency cepstral coefficients: a compact description of the spectral envelope. Modes: `playlist`,
`full`; also returned by a request for [`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `mfcc_mean` | list of 13 float | from dB values; unbounded | Mean per coefficient over all frames |
| `mfcc_std` | list of 13 float | >= 0 | Standard deviation per coefficient |
| `mfcc_delta_mean` | list of 13 float | >= 0 | Mean absolute frame-to-frame change per coefficient |

Index `k` is coefficient `k`. Index `0` follows the overall level, indices `1` to `12` the shape of the
envelope from coarse to fine. On digital silence `mfcc_mean[0]` is about `-1131.4` and the others are about
0. Method: [Mel bands and MFCC](methods/tonal-spectral.md#mel-bands-and-mfcc).

## `chroma`

Relative strength of the 12 pitch classes. Modes: `playlist`, `full`; also returned by a request for
[`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `chroma_mean` | list of 12 float | 0 to 1 | Mean over all frames; in each frame the strongest class is 1 |
| `chroma_std` | list of 12 float | 0 to 0.5 | Standard deviation per class |
| `chroma_delta_mean` | list of 12 float | 0 to 1 | Mean absolute frame-to-frame change per class |

Order: C, C#, D, D#, E, F, F#, G, G#, A, A#, B, assuming A4 = 440 Hz. All values are `0.0` on digital
silence. Method: [Chroma and tuning](methods/tonal-spectral.md#chroma-and-tuning).

## `spectral_shape`

Asymmetry, peakedness and tilt of the spectrum. Modes: `playlist`, `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `spectral_skewness_mean` | float | dimensionless, unbounded | Third standardized moment about the centroid; positive with a tail toward high frequencies |
| `spectral_kurtosis_excess_mean` | float | dimensionless, >= -2, no upper limit | Fourth standardized moment minus 3 |
| `spectral_slope_db_per_octave_mean` | float | dB per octave, unbounded | Slope of a line through octave-band levels, band centres 62.5 to 8000 Hz |
| `spectral_decrease_mean` | float | dimensionless, <= 1, no lower limit | Emphasis of the lowest bins relative to the DC bin |

Each value averages only the frames where it is defined; silent frames are skipped. A value of exactly
`0.0` for all four means that no frame was defined. Method:
[Spectral features](methods/tonal-spectral.md#spectral-features).

## `spectral_texture`

Change, peakiness and disorder of the magnitude spectrum. Modes: `playlist`, `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `spectral_flux_mean` | float | 0 to 1 | Mean increase between consecutive normalized spectra; independent of level |
| `spectral_flux_std` | float | 0 to 0.5 | Standard deviation of the same values |
| `spectral_crest_mean` | float | >= 1, or `0.0` | Largest over mean magnitude |
| `spectral_entropy_mean` | float | 0 to 1 | Normalized entropy: 0 for a single bin, 1 for a flat spectrum |
| `spectral_irregularity_mean` | float | 0 to 2 | Level differences between neighbouring spectral peaks from 40 to 5000 Hz |

Each value averages only the frames where it is defined: flux needs two consecutive frames that are not
silent, irregularity needs two spectral peaks. A value is `0.0` when it is defined in no frame. Method:
[Spectral features](methods/tonal-spectral.md#spectral-features).

## `mel_bands`

Mean level and spread of the mel spectrogram per band. Modes: `playlist`, `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `mel_bands_mean` | list of 128 float | dB, >= `mel_bands_floor_db`, no upper limit | Mean of the dB values per band over all frames |
| `mel_bands_std` | list of 128 float | dB, >= 0 | Standard deviation per band |
| `mel_bands_floor_db` | float | dB, >= -100 | Lowest value a cell can take: the loudest cell minus 80 dB, or -100 dB if that is higher |

Index `0` is the lowest band. The 128 bands cover 0 Hz to half the analysis rate, so the same index means
another frequency at another rate. The band centres are:

```python
half_rate = record["provenance"]["sample_rate"] / 2
centres_hz = sonara.mel_frequencies(n_mels=130, fmin=0.0, fmax=half_rate)[1:-1]
```

The dB values are relative to a power of 1 in the unnormalized FFT, not to full scale, and can be positive.
On digital silence every mean and the floor are `-100.0`. Method:
[Mel bands and MFCC](methods/tonal-spectral.md#mel-bands-and-mfcc).

## `tuning`

Deviation of the recording from A4 = 440 Hz. Modes: `playlist`, `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `tuning_offset_cents` | float or `None` | cents, -50 <= x < 50 | Offset from the equal-tempered grid; positive is sharp |
| `tuning_confidence` | float | 0 to 1 | Agreement of the spectral peaks on one grid; `0.0` when there are no peaks |

`None` when: `tuning_offset_cents`, if the confidence is below `max(0.08, 1.5 / sqrt(n))`, where
`n` is the number of frames that contain a usable peak. The second term applies below 352 such frames
(about 8 s at 22050 Hz). The confidence is stored in either case.

The offset wraps at 50 cents: compare two tracks by a circular difference. Chroma, key and chords are not
corrected by it. Method: [Chroma and tuning](methods/tonal-spectral.md#chroma-and-tuning).

## `chords`

Major and minor chords per beat. Modes: `playlist`, `full`; also returned by a request for
[`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `chord_sequence` | list of str | labels, see below | One label per beat window |
| `chord_events` | list of dict | see below | Runs of equal labels with their time span |
| `chord_change_rate` | float | changes per second, >= 0 | Label changes in `chord_sequence` divided by `duration_sec` |
| `predominant_chord` | str | label or `"N"` | Most frequent chord; a tie goes to the alphabetically first. `"N"` only when the track has no chord |

Labels are a root spelled with sharps (`C`, `C#`, ... `B`) for major, and the root with `m` (`Am`) for minor.

Beat windows run from the start of the signal to `beats[0]`, then from beat to beat, then from the last beat
to the end. The first window is left out if `beats[0]` is 0, the last one if the last beat is already at the
end of the frame grid, so `chord_sequence` has `n_beats - 1` to `n_beats + 1` entries. Use `chord_events` for
times.

| Inner key of `chord_events` | Type | Meaning |
|---|---|---|
| `label` | str | As in `chord_sequence` |
| `start_sec`, `end_sec` | float | Seconds; events are contiguous, from 0 to `duration_sec` |

Sentinels:

- Without beats, both lists are empty, `chord_change_rate` is `0.0` and `predominant_chord` is `"N"`.
- `"N"` in `chord_sequence` marks a window without any spectral peak, for example digital silence. Faint noise
  still gets a chord.

Method: [Chords](methods/tonal-spectral.md#chords).

## `dissonance`

Sensory roughness of simultaneous spectral peaks. Modes: `playlist`, `full`; also returned by a request for
[`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `dissonance` | float | 0 to 1 | Mean over all frames; higher is more dissonant |

A frame with fewer than two peaks counts as `0.0`. Method:
[Dissonance](methods/tonal-spectral.md#dissonance).

## `key`

Musical key of the whole track. Modes: `playlist`, `full`; also returned by a request for
[`embedding`](#embedding).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `key` | str | `"<root> major"` or `"<root> minor"`, roots spelled with sharps | Best of the 24 keys, for example `"A minor"` |
| `key_confidence` | float | 0 to 1 | Lead of the best key over the second best, relative to the best; not a correlation and not a probability |
| `key_camelot` | str | `"1A"` to `"12B"` | Camelot code of `key`; `A` is minor, `B` is major |

There is no undecided state. On digital silence the result is `"C major"`, `"8B"` with a confidence of
`0.0`. Method: [Key](methods/tonal-spectral.md#key).

## `tempo_curve`

Local tempo between beats. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `tempo_curve` | list of `max(n_beats - 1, 0)` float | BPM, >= 0 | Tempo of each beat interval, smoothed by a median over 5 intervals |
| `tempo_variability` | float | >= 0 | Standard deviation of `tempo_curve` divided by its mean |

With fewer than two beats the list is empty and `tempo_variability` is `0.0`, which is also the value of a
perfectly constant tempo. The intervals are measured on `beat_times_sec`, not on the rounded `beats`. The
first two and last two values are not smoothed. Method: [Tempo curve](methods/rhythm.md#tempo-curve).

## `time_signature`

Whether the beats group in twos or in threes. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `time_signature` | str | `"4/4"`, `"3/4"` or `"N/A"` | `"4/4"` stands for every duple and quadruple metre, `"3/4"` for every triple one |
| `time_signature_confidence` | float | 0 to 1 | Distance between the duple and the triple reading |

`"N/A"` is the undecided value; the field is never `None`. If the confidence is present, the grouping was
measured but is no clearer than noise.

Absent when: `time_signature_confidence` is absent if the grouping could not be measured, mainly because
fewer than 18 beats were usable (the first and last beat never are). `time_signature` is then `"N/A"`.

Method: [Time signature](methods/rhythm.md#time-signature).

## `beatgrid`

Exact beat times, bar starts and steadiness of the grid. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `beat_times_sec` | list of `n_beats` float | seconds, ascending | Time of each entry of `beats`, not rounded to frames |
| `grid_offset_sec` | float | seconds, >= 0 | Time of `beats[0]`, rounded to a frame |
| `downbeats` | list of int | frame index, ascending | The beats that start a bar |
| `four_bar_starts` | list of int or `None` | frame index, ascending | The downbeats that start a block of four bars |
| `grid_stability` | float | 0 to 1 | How evenly the tracked beats are spaced: 1 minus the median absolute deviation of the beat intervals over their median |

`None` when: `four_bar_starts`, if there are fewer than 8 bars of beats, or if nothing in the track
changes enough to place the blocks. With a grid preset other than `sonara` it is also `None` when the
preset's count of four breaks.

Sentinels: without beats, `beat_times_sec` and `downbeats` are empty and `grid_offset_sec` is `0.0`.
`grid_stability` is `0.0` with fewer than three tracked beats.

A bar has three beats if the metre is found to be triple, otherwise four. `grid_stability` always describes
the beats of the `sonara` tracker, whatever the grid preset. Method:
[Beat grid](methods/rhythm.md#beat-grid).

## `hpss`

Share of percussive energy. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `hpss_percussive_ratio` | float | 0 to 1 | Percussive energy over the sum of harmonic and percussive energy |

The value is `0.0` on digital silence, and a steady tone reads close to it. Method:
[Percussive ratio](methods/rhythm.md#percussive-ratio).

## `rhythm_levels`

Strength of two subdivisions relative to the beat. Modes: `playlist`, `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `rhythm_level_double_ratio` | float or `None` | >= 0, unbounded | Eighth-note level relative to the beat |
| `rhythm_level_one_and_half_ratio` | float or `None` | >= 0, unbounded | One-and-a-half level (triplets, shuffle) relative to the beat |
| `rhythm_level_confidence` | float | 0 to 1 | How well the onset envelope repeats at the beat period of `bpm` |

`None` when: both ratios together, with a confidence of `0.0`, if the track is shorter than 8 s,
if its onset envelope never varies, or if it does not repeat at the beat period. The two ratios are counted
from `bpm`, so a tempo range that changes `bpm` changes them too. Method:
[Rhythm levels](methods/rhythm.md#rhythm-levels).

## `structure`

Sections of the track. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `segments` | list of dict, at least one | see below | Contiguous sections from 0 to `duration_sec` |
| `intro_end_sec` | float | seconds, 0 to `duration_sec` | Where the main part begins; `0.0` without an intro |
| `outro_start_sec` | float | seconds, 0 to `duration_sec` | Where the main part ends; equal to `duration_sec` without an outro |

| Inner key of `segments` | Type | Unit and range | Meaning |
|---|---|---|---|
| `start_sec`, `end_sec` | float | seconds | Limits of the section |
| `strength` | float or `None` | 0 to 1 | Amount of change at `start_sec`, relative to the largest change in the track |

`None` when: `strength`, for the first section, for a boundary less than 4 bars from either end of
the track, and for every section if the track has fewer than 16 bars or no measurable change. It does not
mean that nothing changes there.

Digital silence is one section. With fewer than 16 bars there is no intro and no outro. Method: [Structure](methods/loudness-structure-similarity.md#structure).

## `embedding`

Hand-crafted vector for comparing tracks. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `embedding` | list of 48 float | 0 to 1 | Scaled copies of other fields, see below |
| `embedding_version` | int | | Layout of the vector; compare with `sonara.SIMILARITY_VERSION` |

`features=["embedding"]` also returns the keys of `bandwidth`, `rolloff`, `flatness`, `contrast`, `mfcc`,
`chroma`, `chords`, `dissonance` and `key`.

| Index | Source |
|---|---|
| 0 to 12 | `mfcc_mean` |
| 13 to 24 | `chroma_mean`, from C |
| 25 to 30 | `spectral_contrast_mean`, entries 0 to 5 |
| 31 to 34 | means of centroid, bandwidth, rolloff, flatness |
| 35, 36 | `bpm`, `onset_density` |
| 37 | unused, always 0.5 |
| 38 | regularity of `beats` |
| 39, 40 | `loudness_lufs`, `dynamic_range_db` |
| 41, 42 | `dissonance`, `chord_change_rate` |
| 43 to 45 | `key`: two coordinates on the circle of fifths, then 1 for major and 0 for minor |
| 46, 47 | unused, always 0.5 |

Method: [Similarity](methods/loudness-structure-similarity.md#similarity).

## `aggression`

Sharpness and roughness of the mono mix at the native rate, both at a fixed listening level. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `aggression_harshness` | float | acum, >= 0, unbounded | Sharpness; higher is sharper |
| `aggression_tension` | float | asper, >= 0, unbounded | Roughness; higher is rougher |

Neither value is a 0 to 1 score: both can exceed 1. Both are `0.0` when the mono mix has no integrated
loudness: silence, less than 400 ms, a level below -70 LUFS, or channels that cancel in the mix. Method:
[Aggression](methods/loudness-structure-similarity.md#aggression).

## `fingerprint`

Acoustic fingerprint for finding duplicates. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `fingerprint` | str | base64 of little-endian unsigned 32-bit words | About 8 words per second of audio |
| `fingerprint_version` | int | | Format of the fingerprint; compare with `sonara.FINGERPRINT_VERSION` |

Absent when: both keys are absent if the audio is shorter than about 0.31 s. Digital silence does produce a
fingerprint, so two silent files match each other. Method:
[Fingerprint](methods/loudness-structure-similarity.md#fingerprint).

## `loudness`

Loudness details of the input channels. Mode: `full`. The integrated value `loudness_lufs` is
[always present](#always-present).

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `true_peak_db` | float | dBTP, unbounded | Highest peak over the channels at 4 times oversampling; above 0 is possible |
| `replaygain_db` | float | dB, unbounded | Gain to reach -18 LUFS: `-18 - loudness_lufs` |
| `loudness_curve` | list of float | LUFS, >= -70 | Loudness of 3 s windows, one per second |
| `loudness_momentary_max_db` | float | LUFS, unbounded | Loudest 400 ms window |
| `loudness_short_term_max_db` | float | LUFS, unbounded | Loudest 3 s window |
| `loudness_range_lu` | float | LU, >= 0 | Loudness range (LRA) |

Absent when:

- `true_peak_db`: no sample exceeds `1e-12` in magnitude.
- `replaygain_db`: `loudness_lufs` is undefined, that is `-70.0`.
- `loudness_momentary_max_db`: silence in the measured channels, or less than 400 ms.
- `loudness_short_term_max_db`: the same silence, or less than 3 s.
- `loudness_range_lu`: fewer than two 3 s windows pass the gates, which is always so below about 3.1 s.

`loudness_curve` is present whenever the feature ran. It is empty below 3 s, and a window below the absolute
gate reads `-70.0`. The two maxima are not gated and can lie below -70 on very quiet input. Method:
[Loudness](methods/loudness-structure-similarity.md#loudness).

## `native_dynamics`

Peak and crest factor of the input channels. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `sample_peak_dbfs` | float | dBFS, unbounded; above 0 only beyond full scale | Largest absolute sample over the channels |
| `crest_factor_db` | float | dB, >= 0 | Peak over the RMS of all samples of all channels |
| `crest_factor_frame_mean_db` | float | dB, >= 0 | Mean crest factor per frame of the envelope grid |

Absent when: `sample_peak_dbfs` and `crest_factor_db` are absent if no sample exceeds `1e-12` in magnitude.
`crest_factor_frame_mean_db` is absent if no frame has an RMS above -70 dBFS.

Method: [Dynamics](methods/loudness-structure-similarity.md#dynamics).

## `amplitude_envelope`

Peak level over time on the input channels. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `amplitude_envelope` | list of float | linear amplitude, >= 0 | Largest absolute sample over the channels in each frame; above 1 only beyond full scale |
| `amplitude_envelope_hop_sec` | float | seconds, constant 512 / 22050 | Distance between frame centres |
| `amplitude_envelope_frame_sec` | float | seconds, constant 2048 / 22050 | Length of a frame |

The grid is fixed in seconds and does not depend on either sample rate, so its indices match analysis frames
only when `provenance["sample_rate"]` is 22050. All three keys are present whenever the feature ran; the
envelope of silence is all `0.0`. Method: [Dynamics](methods/loudness-structure-similarity.md#dynamics).

## `stereo_field`

Width and left/right correlation of the input channels. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `stereo_side_ratio` | float | 0 to 1 | Share of the side signal in the energy: 0 for identical channels, 1 for inverted ones |
| `stereo_side_ratio_low` | float | 0 to 1 | The same below 150 Hz |
| `stereo_correlation_mean` | float | -1 to 1 | Mean correlation of left and right over frames of 2048 / 22050 s |
| `stereo_correlation_p05` | float | -1 to 1 | 5th percentile of the same frames |

A single channel is read as identical left and right: ratios `0.0`, correlations `1.0`. A frame in which one
channel is constant counts as a correlation of `0.0`.

Absent when:

- all four: the input has more than two channels;
- `stereo_side_ratio`: the mean variance of the two channels is below -70 dB;
- `stereo_side_ratio_low`: the same after the low-pass, or the native rate is 300 Hz or less;
- both correlations: there is no complete frame in which a channel has a variance of at least -70 dB, for
  example on silence or below about 93 ms.

Method: [Stereo field](methods/loudness-structure-similarity.md#stereo-field).

## `silence`

Silence at the start and end. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `leading_silence_sec` | float | seconds, >= 0 | Time before the first run of six frames at or above -60 dBFS RMS |
| `trailing_silence_sec` | float | seconds, >= 0 | Time after the last such run |

Both are whole numbers of hops. If the track has no such run, both hold the length of the whole frame grid,
which is up to one hop longer than `duration_sec`. A signal of fewer than six frames needs all its frames to
sound. Method: [Silence](methods/loudness-structure-similarity.md#silence).

## `key_candidates`

The three best keys. Mode: `full`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `key_candidates` | list of 3 `(key, camelot, score)` tuples | str, str, float 0 to 1 | Best first; `score` is the correlation with the key profile, negative values set to 0 |

The first entry equals `key` and `key_camelot`. `score` and `key_confidence` measure different things and
must not be compared. On digital silence the entries are `C major`, `C minor` and `C# major` with a score of
`0.0`. Method: [Key](methods/tonal-spectral.md#key).

## `tags`

Metadata stored in the file. Files only: mode `full` or an explicit request, through `analyze_file` or
`analyze_batch`.

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `tags` | dict | see below | Tags as written in the file; Sonara does not verify them |

| Inner key of `tags` | Type | Meaning |
|---|---|---|
| `title`, `artist`, `album`, `genre` | str | Text with surrounding spaces removed, never empty |
| `year` | int | Year of the recording or release date of this edition |
| `original_year` | int | Year of the original release, only from a tag for it; never copied from `year` |
| `track_no` | int | Track number |

An inner key is present only if the file has that tag. A file without any of them gives an empty dict.

Absent when: the input is a `.wav` file, even one that contains tags, or an array passed to
`analyze_signal`.

## Batch failures

`analyze_batch` returns one entry per input path, in input order. A file that cannot be analyzed gives an
entry with exactly these keys and no analysis fields:

| Key | Type / shape | Unit and range | Meaning |
|---|---|---|---|
| `path` | str | | The input path |
| `error` | str | | Message for people. It can contain the path and text from the operating system; do not parse it |
| `error_kind` | str | see below | Stable category |

| `error_kind` | Cause |
|---|---|
| `"io"` | The file could not be opened or read, for example because it does not exist or ends unexpectedly |
| `"unsupported_format"` | No decoder recognises the container or codec |
| `"decode"` | The file was recognised, but its audio could not be decoded |
| `"invalid_audio"` | No samples, a sample that is not finite, or a sample rate the settings do not support |
| `"insufficient_data"` | The audio is too short for a computation; a short file alone does not cause it, see the "Absent when" lines above |
| `"compute"` | An internal numerical failure |

`entry.failed` is true for these entries. The key `error` exists only in them. Settings that are wrong for
the whole call raise an exception instead; see [Errors](python-api.md#errors).
