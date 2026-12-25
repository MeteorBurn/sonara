# sonara

**High-performance audio analysis library for Python, written in Rust.**

[Документация на русском: API, модули, алгоритмы и DSP](docs/ru/README.md)

Feature extraction, batch analysis, and built-in perceptual features (energy, danceability, valence, key, chords) for playlist generation and music discovery.

> *sonara* — from Latin *sonare*, "to sound, to resonate"

## Quick Start

```bash
python -m pip install https://github.com/MeteorBurn/sonara/releases/download/v0.3.7-bpm-precision-20261005/sonara-0.3.7-cp310-abi3-win_amd64.whl
```

One call gets you 30+ features — tempo, key, chords, energy, mood, timbre — in ~11 ms per 10-second track:

```python
import sonara

r = sonara.analyze_file("track.mp3", mode="playlist")
r.print()
# TrackAnalysis  (3:42)
#
#   Rhythm
#     BPM            128.3
#     Beats          475
#     Onset density  3.21/sec
#
#   Tonal
#     Key                A minor (8A)  (conf 0.81)
#     Predominant chord  Am
#     Chord changes      1.42/sec
#     Dissonance         0.183
#
#   Perceptual
#     Energy         0.78
#     Danceability   0.71
#     Valence        0.42
#     Acousticness   0.12
#     Loudness       -9.2 LUFS
#     Dynamic range  12.4 dB
```

The result is a plain dict subclass — `r['bpm']`, `**r`, and `json.dumps(r)` all work as expected.

Scale to your whole library in parallel across all CPU cores:

```python
from pathlib import Path

files = [str(p) for p in Path("~/Music").expanduser().rglob("*.mp3")]
results = sonara.analyze_batch(files, mode="playlist")
```

An analysis has two settings: `mode` picks which features are computed, `grid_mode` which algorithm finds the tempo and the beats (in the source tree, not yet in the release wheel):

```python
r = sonara.analyze_file("track.mp3", mode="playlist", grid_mode="high_precision")
```

See [Two kinds of presets](#two-kinds-of-presets).

This fork release provides a Windows x64 wheel. Requires Python 3.10+.

The package is based on SONARA 0.3.7 with Symphonia 0.6.1, patched Hound 3.5.1, WAV fallback, and reduced metadata probing when tags are not requested. This release measures tempo and beats precisely (analysis schema `7`): `bpm` is the tempo of the tracked beats, steady tracks report their exact integer tempo, and the tempo level is chosen by how well each candidate level's beats fit the onsets. Every field keeps its meaning and units, but stored schema-6 `bpm`, `beats` and `downbeats` differ from a fresh run — see [CHANGELOG.md](CHANGELOG.md).

The Quick Start above installs the `v0.3.7-bpm-precision-20261005` release wheel (package version `0.3.7`) — [BUILD-METADATA.md](BUILD-METADATA.md) records that release, its exact source commit and its verification. The source tree is the development version `0.3.8.dev1` with analysis schema `8`, ahead of that wheel; the same file records its latest local build. On other platforms, build from a source checkout with `maturin build --release`.

Installing `sonara` from PyPI retrieves the upstream package. Upstream also provides Linux and macOS wheels.

## Analysis Pipeline

sonara includes a fused analysis pipeline that extracts all features in a single optimized pass.

### Two kinds of presets

| Setting | What it picks | Values | Default |
|---|---|---|---|
| `mode` | Which features are computed | `compact`, `playlist`, `full` | `compact` |
| `grid_mode` | Which algorithm finds the beat grid | `sonara`, `normal`, `dynamic`, `high_precision`, `high_precision_dynamic`, `high_precision_auto` | `sonara` |

The two are independent: any `mode` goes with any `grid_mode`. `grid_mode` adds no feature; it changes the values of those that rest on the beats: `bpm`, `beats`, downbeats, meter, tempo curve, sections, chords by beat, danceability, mood and the similarity vector. Loudness, spectrum, timbre, key and fingerprint are the same in every `grid_mode`. Results of different grid presets are not comparable, so use one for a whole library; `provenance` records both settings.

[Modes](#modes) lists the features, [Grid presets](#grid-presets) the algorithms, their accuracy and limits.

### Modes

| Mode | Features | Time (10s track) | Use case |
|------|----------|-------------------|----------|
| **`compact`** | 11 core features | ~3 ms | Fast scanning, metadata |
| **`playlist`** | 30+ features incl. tonal & perceptual | ~11 ms | Playlist generation, music discovery |
| **`full`** | Every feature: playlist + time signature + all opt-in features | ~26 ms | Research, comprehensive analysis |

Passing `features=[...]` replaces the mode: only the listed features are returned (plus the core fields every run reports), and the mode's own set is not added. To get playlist plus one more feature, list the features you want or use `full`.

### Files and signals

`analyze_file` and `analyze_batch` decode a file; `analyze_signal` takes audio that is already in memory. Both inputs go through the same analysis:

```python
r = sonara.analyze_signal(y, sr=44100, target_sr=22050, mode="playlist")
```

- `y` is floating-point samples in `[-1, 1]`: a 1-D array (mono) or a 2-D array shaped `(channels, samples)`. Integer samples raise `TypeError`. A 2-D array with more channels than samples raises `ValueError`: it is `(samples, channels)`, the layout other libraries use, and needs transposing (`y.T`).
- `sr` is the sample rate of `y`. `target_sr` is the rate the analysis runs at; without it the analysis runs at `sr`.
- Loudness, dynamics and the stereo field are measured on the channels at their own rate: the file's, or `sr` of the signal. Everything else is computed on the mono mix (the mean of the channels) resampled to the analysis rate.
- Every result carries `native_sample_rate` and `native_channels`: the rate and the number of channels those features were measured on.
- Only `tags` needs a file.

### Compact mode (default)

Core signal features, always computed:

```python
r = sonara.analyze_file("track.mp3", mode="compact")

r['bpm']                    # Tempo (BPM)
r['bpm_raw']                # Tempo before optional bpm_min/bpm_max alignment
r['bpm_confidence']         # Trust signal for bpm, 0-1 (>0.7 steady, <0.45 suspect)
r['bpm_candidates']         # Top tempo candidates as [bpm, score] pairs, best first
r['beats']                  # Beat frame positions; evenly spaced when the tempo is a constant integer
r['onset_frames']           # Onset positions
r['onset_density']          # Onsets per second
r['rms_mean']               # Average loudness (RMS)
r['rms_max']                # Peak loudness (RMS)
r['loudness_lufs']          # Integrated loudness (LUFS, ITU-R BS.1770 / EBU R128)
r['native_sample_rate']     # Rate the loudness was measured at (Hz)
r['native_channels']        # Number of channels it was measured on
r['dynamic_range_db']       # Loudness range (p95 - p5, dB)
r['spectral_centroid_mean'] # Brightness (Hz)
r['zero_crossing_rate']     # Percussiveness proxy
r['duration_sec']           # Track length
r['provenance']             # How the result was produced: {"schema_version",
                            # "sample_rate" (effective Hz), "hop_length",
                            # "mode", "grid_mode",
                            # "requested_features" (when features=[...])}
                            # Frame indices convert to seconds as
                            # frame * hop_length / sample_rate.
```

### Playlist mode

Everything for playlist generation: spectral features, MFCCs (timbre fingerprint), chroma (harmony), tonal analysis (chords, dissonance), plus perceptual features:

```python
r = sonara.analyze_file("track.mp3", mode="playlist")

# Perceptual features (0.0 - 1.0)
r['energy']           # Perceived intensity (loudness + brightness + activity)
r['danceability']     # Beat regularity + tempo sweet spot + rhythm
r['valence']          # Mood (0 = sad/dark, 1 = happy/bright)
r['acousticness']     # Acoustic vs electronic character (electronic < 0.3, acoustic > 0.6)

# Note: acousticness and danceability absolute scales were recalibrated in 0.2.4
# (schema v3). Orderings are largely preserved, but consumers with 0.2.2/0.2.3-era
# numeric cutoffs on these fields must re-derive them.

# Musical key
r['key']              # e.g. "C major", "A minor"
r['key_camelot']      # Camelot wheel code for DJ harmonic mixing, e.g. "8B", "8A"
r['key_confidence']   # How confident the key detection is (0.0 - 1.0)

# Tonal analysis
r['chord_sequence']        # Beat-synchronous chord labels, e.g. ["Am", "F", "C", "G"]
r['chord_events']          # Time-spanned chords (merged runs of chord_sequence):
                           # [{"label": "Am", "start_sec": 0.0, "end_sec": 4.1}, ...]
                           # contiguous, covering the whole track
r['predominant_chord']     # Most frequent chord
r['chord_change_rate']     # Chord changes per second (harmonic complexity)
r['dissonance']            # Sensory dissonance (0 = consonant, 1 = rough)

# Spectral features
r['spectral_bandwidth_mean']   # Frequency spread
r['spectral_rolloff_mean']     # Frequency below which 85% of energy sits
r['spectral_flatness_mean']    # Tonal (0) vs noise-like (1); like the contrast,
r['spectral_contrast_mean']    # peak-valley ratio per band (7 values), a mean
                               # over sounding frames: within 60 dB of the
                               # loudest frame, so silence and fades stay out
r['mfcc_mean']                 # Timbre fingerprint (13 coefficients)
r['chroma_mean']               # Pitch class distribution (12 values)
r['spectral_skewness_mean']    # Spectral shape (fork): skewness, also
r['spectral_kurtosis_excess_mean']      # excess kurtosis,
r['spectral_slope_db_per_octave_mean']  # octave-band tilt (pink ≈ -3 dB/oct),
r['spectral_decrease_mean']             # low-frequency emphasis (<= 1; < 0 on
                                        # a DC offset); means over
                                        # non-silent frames
r['spectral_flux_mean']        # Spectral texture (fork): frame-to-frame change
r['spectral_flux_std']         # of the normalized spectrum (0..1) and its std,
r['spectral_crest_mean']       # peakiness max/mean |X| (>= 1),
r['spectral_entropy_mean']     # spectral entropy (0 tonal .. 1 flat),
r['spectral_irregularity_mean']  # Jensen irregularity of the spectral peaks
r['mel_bands_mean']            # Mel bands (fork): per-band mean and std of the
r['mel_bands_std']             # log-mel spectrogram in dB (128 values each),
r['mel_bands_floor_db']        # and its dB floor (loudest cell - 80 dB, >= -100)
r['tuning_offset_cents']       # Tuning (fork): cents from A4 = 440 Hz, [-50, 50),
r['tuning_confidence']         # None when this confidence (0..1) is below 0.08
r['rhythm_level_double_ratio']        # Rhythm levels (fork): eighth-note level and
r['rhythm_level_one_and_half_ratio']  # one-and-a-half level against the beat (>= 0,
r['rhythm_level_confidence']          # or None), with a 0..1 confidence

# Frame statistics (fork): how the per-frame values behind the _mean fields move.
# Same frames as the means; each key comes with its base feature.
r['spectral_centroid_std']     # Spread over time (also rms_std, mfcc_std, ...)
r['mfcc_delta_mean']           # Mean |frame-to-frame change| (also rms, centroid,
                               # bandwidth, chroma)
r['spectral_rolloff_p10']      # Quantiles: rms p10/p90/iqr, centroid iqr,
                               # rolloff p10/p90, flatness p10/p90/iqr
```

### Full mode

Adds expensive rhythm analysis features on top of playlist mode:

```python
r = sonara.analyze_file("track.mp3", mode="full")

r['tempo_curve']                # Per-beat BPM values, from beat positions
                                # finer than a frame
r['tempo_variability']          # Coefficient of variation of tempo
r['time_signature']             # "4/4" (beats group in twos or fours),
                                # "3/4" (in threes, 6/8 included) or "N/A"
                                # (the grouping is no clearer than noise, or
                                # there are under 18 usable beats)
r['time_signature_confidence']  # How clear that grouping is (0..1); absent
                                # under 18 usable beats
```

Full mode also computes every opt-in feature: `beatgrid`, `hpss`, `structure`, `embedding`, `aggression`, `fingerprint`, `loudness`, `native_dynamics`, `amplitude_envelope`, `stereo_field`, `silence`, `key_candidates`, `vocalness`, `mood`, `instrumentalness` and `tags`. Their keys are described in the sections below.

`tags` is file-only: it needs the file's metadata, so in full mode it comes only from `analyze_file` / `analyze_batch`. With `analyze_signal` its key is absent and no error is raised.

### BPM range alignment

For host applications with a project-level tempo window — e.g. a DJ library
configured with a lowest/highest BPM — pass `bpm_min` and `bpm_max`. When both
are given, the estimated tempo is folded by octaves until it lands inside the
range: values below `bpm_min` are doubled, values above `bpm_max` are halved.
This corrects the half/double-tempo octave errors common on electronic music.

```python
# 79-192 BPM window (matching a typical electronic-music library)
r = sonara.analyze_file("track.mp3", mode="playlist", bpm_min=79.0, bpm_max=192.0)

r['bpm']              # Tempo folded into [79, 192]
r['bpm_raw']          # Tempo before alignment (what you'd get without the range)
r['bpm_confidence']   # How firmly the tempo is anchored, 0-1 (trust signal, not probability)
r['bpm_candidates']   # Ranked [bpm, score] candidates the estimate was chosen from
```

Both bounds must be provided together, be finite and positive with
`bpm_min < bpm_max`, and span about one octave or more
(`bpm_max + 1 >= 2 * bpm_min`, so Rekordbox's one-octave ranges such as 68–135
work); a tempo within 0.1% of an edge stays at that edge's octave. The range
only folds the reported tempo; it plays no part in choosing the tempo level.
Alignment is opt-in: without a range, `bpm` equals `bpm_raw`. The same
parameters are available on the lower-level beat tracker:

```python
tempo, beats = sonara.beat_track(y=y, sr=sr, bpm_min=79.0, bpm_max=192.0)
```

### Grid presets

`grid_mode` picks the algorithm behind `bpm`, `beats` and everything counted on them. It combines freely with `mode` ([Two kinds of presets](#two-kinds-of-presets)):

```python
r = sonara.analyze_file("track.flac", mode="playlist", grid_mode="high_precision")
r['provenance']['grid_mode']   # "high_precision"
sonara.GRID_MODES              # every preset, the default first
```

| `grid_mode` | Algorithm | Tempo |
|---|---|---|
| `"sonara"` (default) | SONARA's own tracker | chosen by the tracker |
| `"normal"` | band envelopes and drum patterns | one for the track |
| `"dynamic"` | the same | follows a tempo that changes |
| `"high_precision"` | the same, with a neural network | one for the track |
| `"high_precision_dynamic"` | the same, with a neural network | follows a tempo that changes |
| `"high_precision_auto"` | the same, with a neural network | chooses between the two |

`analyze_file`, `analyze_signal` and `analyze_batch` all take `grid_mode`, one per call; an unknown name raises `ValueError`. The presets other than `"sonara"` reproduce the analysis of Rekordbox 7, without needing it ([THIRD-PARTY.md](THIRD-PARTY.md)); what follows is about them.

- **Accuracy.** Against the grids of Mixed In Key on 700 tracks (agreement, not truth) `"high_precision"` was on the beat on 667 and half a beat off on 14; `"sonara"` on 655 and 18. On the 100 hand-labelled songs of RWC Popular it found the beats better (F 0.90 against 0.87) and the bar starts worse (0.63 against 0.72). It is not always right: like `"normal"`, it can sit half a beat off on some tracks. `"high_precision_auto"` can take a steady track for one that changes; the tempo of the changing path is the median over beats on frames of about 10 ms, so it can read 136.36 for a steady 136.
- **Exact times.** Request `beatgrid` for `beat_times_sec`; `beats` are the same beats rounded to frames.
- **BPM range.** `bpm_min` / `bpm_max` fold these grids too. Without a range they are folded into 70–180, except the high precision beats of a changing tempo, which keep their octave. The range is taken to the hundredth of a BPM: 180.01 is halved. The network finds beats between 70 and 180 BPM only (76–198 in audio analysed at 48 kHz).
- **Bars.** They count bars of four. Where the meter reads `"3/4"`, the bars come from SONARA's own method on their beats.
- **Input.** These grids are made from the input's own channels, not from the resampled mono mix: give `analyze_signal` the signal at its own rate and set `target_sr`. A mono signal at 22 050 Hz works too, with a few more misses. Sample rates other than 44.1 and 48 kHz are converted first; rates that are not a multiple of 50 Hz (11 025) or lie outside 8–200 kHz are an error for the whole file.
- **Time.** SONARA leaves out the silence an encoder puts in front of an MP3, Rekordbox keeps it: the same beat reads about 25 or 51 ms later in Rekordbox. In WAV, AIFF and FLAC the times are equal.
- **No beats found.** `beats` is then empty and `bpm` is SONARA's own estimate.
- **Licence.** The high precision modes run madmom's downbeat network. Its weights are licensed CC BY-NC-SA 4.0 and **may not be used commercially**; see [THIRD-PARTY.md](THIRD-PARTY.md).

### Beat grid (opt-in)

For DJ-style beat matching, sonara can turn the raw beat list into a *grid*: where the first beat falls, which beats begin each bar (downbeats), and how rigidly the beats fit a constant-tempo lattice. This is **opt-in** — it is computed by `full` mode or an explicit request; the `compact` and `playlist` modes do not compute it, so it adds no cost to them. Request it with `features=["beatgrid"]`:

```python
r = sonara.analyze_file("track.mp3", features=["beatgrid"])

r['beat_times_sec']    # Time (sec) of every beat, not rounded to frames
r['grid_offset_sec']   # Time (sec) of the first beat — the grid anchor
r['downbeats']         # Frame indices of bar-starting beats (subset of beats)
r['four_bar_starts']   # The downbeats that start a 4-bar block, or None
r['grid_stability']    # 0.0-1.0: how rigidly beats fit a constant grid
```

The five keys appear **only** when `beatgrid` is computed (an explicit request or `full` mode); they are absent otherwise. It reuses the beats, the mel spectrogram and the chroma already computed by the pipeline; it needs the chroma, so a `features=["beatgrid"]` request also runs the extended pass:

- **`beat_times_sec`** — the times of `beats` before rounding to frames (a frame is 23 ms at the default rate).
- **`grid_offset_sec`** — the time of the first beat, from its frame.
- **`downbeats`** — the bar is 3 beats long where the meter reads `"3/4"` (the `time_signature` measurement, taken whether or not that field is requested) and 4 beats otherwise; it starts where the music's sections change. In club music a new section starts on the first beat of a 4-bar period (Zehren, Alunno & Bientinesi 2020), so the bar phase is taken from where the sound changes most between beats. Four features vote: the whole mel spectrum (`ln(1 + power)`), the chroma, and the mel bands below 200 Hz and above 5 kHz (these two bounds are the project's choice, not from the literature). For each, the means between consecutive beats are compared over an 8-bar window (Foote checkerboard novelty); the beat offset within a 4-bar period where the changes are strongest gets the vote. The offset with most votes wins, ties going to the larger summed novelty (the aggregation of Automix, the code of Zehren et al.). The bar phase is chosen once per track. The beats of a track at a constant integer tempo lie on one grid already. Other beats are counted on one grid when they hold it in every quarter of the track, so a beat the tracker lost or added in a breakdown does not shift the bars after it; otherwise (a live tempo, or one that changes) they are counted in order. A track with fewer than 8 bars of beats (32 in 4/4) falls back to the kick: the phase pair with the most low (below 200 Hz) minus low-mid (200–800 Hz) accent, then its phase with the stronger low accent.
- **`four_bar_starts`** — the downbeats that start a 4-bar block, from the same vote: the winning offset within the 4-bar period. There is one block count per track, so a part whose length is not a multiple of 4 bars moves the music off the blocks after it. The field is meant for electronic music with a steady beat and is weak on pop songs: against hand-made labels of 35 of them only half of the marked 4-bar starts were hit. `None` when the kick chose the bars (fewer than 8 bars of beats).
- **`grid_stability`** — `clamp(1 - MAD / median, 0, 1)`, where the inter-beat intervals have median `median` and median absolute deviation `MAD`. The intervals are measured between the beats' sub-frame positions, so the score is continuous: a sequenced track reads about `0.99`, a live performance lower; jitter lowers the score monotonically. Useful both as a confidence measure and, in future, for tempo-octave disambiguation via grid regularity.

You can combine it with other features, e.g. `features=["bpm", "beatgrid"]`. Only 3 and 4 beats a bar are known: material in another meter, or a waltz whose meter reads `"N/A"`, gets a 4-beat grid. A triple bar length is more reliable than the bar start in it: on 30-second waltz excerpts the start is right about half the time.

### Loudness & gain (opt-in)

Broadcast-standard loudness and gain metrics — what players and mix software
consume for auto-gain and clip protection. Loudness follows ITU-R BS.1770-5 and
EBU R128 (Tech 3341, 3342) and is measured on the input's own channels at its
own sample rate: every channel of a file at the file's rate, or the array given
to `analyze_signal` at its `sr`. It is not measured on the mono mix at the
analysis rate.

`loudness_lufs`, the integrated (programme) loudness with the absolute
(−70 LUFS) and relative (−10 LU) gates, is part of every result. It reads
`-70.0` when the standard gives no value: digital silence or a signal shorter
than 400 ms.

The rest is the **opt-in** `loudness` group: `full` mode or an explicit request
computes it, the `compact` and `playlist` modes do not (for performance).

```python
r = sonara.analyze_file("track.mp3", features=["loudness"])

r['true_peak_db']                # True peak over the channels (dBTP), 4x oversampled
r['replaygain_db']               # Track gain to reach -18 LUFS: -18 - loudness_lufs
r['loudness_curve']              # Short-term LUFS per window (3 s window, 1 s hop)
r['loudness_momentary_max_db']   # Max momentary (400 ms) loudness (LUFS)
r['loudness_short_term_max_db']  # Max short-term (3 s) loudness (LUFS)
r['loudness_range_lu']           # Loudness range (LRA), EBU Tech 3342 (LU)
```

- **`true_peak_db`** — the highest inter-sample peak over the channels, computed
  on a 4x oversampled signal (windowed-sinc polyphase interpolation, per BS.1770
  Annex 2). A value above `0.0` dBTP means the waveform overshoots full scale
  between samples and can clip a downstream reconstruction filter / DAC. It is
  accurate to the EBU Tech 3341 tolerance (+0.2 / −0.4 dB).
- **`replaygain_db`** — ReplayGain-style track gain to the -18 LUFS reference,
  `-18 - loudness_lufs`. Add it to the signal (or set the player's gain) for
  consistent perceived level across tracks.
- **`loudness_curve`** — the short-term loudness trajectory: one LUFS value per
  3-second window at a 1-second hop, the first window starting at the first
  sample. A window below the absolute gate reads `-70.0`; the list is empty for
  a signal under one window.
- **`loudness_range_lu`** — EBU R128 LRA: the gated 95th-10th percentile spread
  of the short-term distribution (with the -20 LU relative gate). This is the
  standardized counterpart to the approximate `dynamic_range_db`.

A key of the group is absent when its value is undefined (digital silence, a
signal shorter than the window). Channels are read in WAV order (L R C LFE Ls
Rs, the LFE excluded). With more than six channels the layout is unknown: the
loudness is measured on the mono mix as one channel, and the true peak still
covers every channel.

**Peak, crest factor and envelope** — two more opt-in features measured the
same way, on the channels at their own sample rate:

```python
r = sonara.analyze_file(
    "track.flac", features=["native_dynamics", "amplitude_envelope"]
)

r['sample_peak_dbfs']              # max |x| over the channels (dBFS)
r['crest_factor_db']               # track peak / overall RMS (dB)
r['crest_factor_frame_mean_db']    # mean per-frame crest factor, RMS > -70 dBFS
r['amplitude_envelope']            # max |x| per frame; frame k is centred at
r['amplitude_envelope_hop_sec']    # k * hop: 512/22050 s hop and 2048/22050 s
r['amplitude_envelope_frame_sec']  # frames at any sample rate
```

**Gain staging example** — normalize levels and guard against clipping:

```python
r = sonara.analyze_file("track.mp3", features=["loudness"])

gain = r['replaygain_db']            # dB to apply for a -18 LUFS target
# Applying `gain` shifts the true peak by the same amount; check for clipping:
projected_peak = r['true_peak_db'] + gain
if projected_peak > -1.0:            # keep ~1 dB of true-peak headroom
    gain -= (projected_peak + 1.0)   # back off so the peak lands at -1 dBTP

linear_gain = 10 ** (gain / 20.0)
y_out = y * linear_gain
```

### Custom feature selection

Cherry-pick specific features regardless of mode:

```python
r = sonara.analyze_file("track.mp3", features=["bpm", "energy", "key", "chords"])
```

Valid feature names: `bpm`, `beats`, `onsets`, `rms`, `dynamic_range`, `centroid`, `zcr`, `onset_density`, `bandwidth`, `rolloff`, `flatness`, `contrast`, `mfcc`, `chroma`, `spectral_shape`, `spectral_texture`, `mel_bands`, `tuning`, `chords`, `dissonance`, `energy`, `danceability`, `key`, `valence`, `acousticness`, `tempo_curve`, `time_signature`, `rhythm_levels` — plus the **opt-in** features `beatgrid`, `hpss`, `stereo_field`, `structure`, `embedding`, `aggression`, `fingerprint`, `loudness`, `native_dynamics`, `amplitude_envelope`, `silence`, `key_candidates`, `vocalness`, `mood`, `instrumentalness`, `tags`, which the `compact` and `playlist` modes do not compute: use `full` mode or request them explicitly (see their sections below).

### Harmonic/percussive balance (opt-in)

How much of the track's energy is percussive, by median-filter
harmonic/percussive separation (HPSS) of the main-pass magnitude spectrogram.
It is **opt-in** — computed by `full` mode or an explicit request, not by
`compact` or `playlist` — and works with `analyze_file`,
`analyze_batch` and `analyze_signal`:

```python
r = sonara.analyze_file("track.mp3", features=["hpss"])

r['hpss_percussive_ratio']   # HPSS (fork): share of percussive energy, 0..1
                             # (0 = sustained/tonal, 1 = broadband/transient)
```

A median along time estimates the harmonic part and a median along frequency
the percussive part (kernel 0.72 s by 334 Hz, i.e. 31 frames by 31 bins at
22050 Hz, scaled with the sample rate and equal to the default kernel of
`librosa.decompose.hpss` at 22050 Hz; soft mask with exponent 2: the split of
`librosa.decompose.hpss` with that kernel, `power=2.0` and `margin=1.0`); the
value is the percussive share of the summed energy. A steady
tone reads about 0, white noise about 0.5 and a click train about 1. On the
150 songs of MUSDB18-HQ the drum stems read 0.76 (median; 0.38–0.94 for the
middle 80 %), the same songs without drums 0.14 and the full mixes 0.23.
Sustained low drums (kick and tom tails below 150 Hz) count as harmonic and
dense distorted guitars partly as percussive, so the value follows the drum
share closely in pop, rap and electronic music (rank correlation 0.8–0.95 with
the energy share of the drum stem) and hardly at all in heavy metal (about
0.2); each genre is 8–12 songs of MUSDB18-HQ. It is an energy ratio, so loud passages dominate and the overall level
does not change it. The kernel is converted to odd counts of frames and bins
at the analysis sample rate; that keeps the order of tracks (rank correlation
0.97 between 22050 and 44100 Hz) but not the values (about 0.07 higher at
44100 Hz), so compare values only between analyses at one sample rate; the
readings above are for the default 22050 Hz. Digital silence reads `0.0`;
there is no abstention and no confidence field.

### Rhythmic level ratios

How strong the eighth-note level and the one-and-a-half level (triplets,
shuffle, three against two) are next to the beat, read from the
autocorrelation of the onset curve at fractions of the beat period. It is
part of the `playlist` and `full` modes (`compact` does not compute it), can
be requested on its own, and works with `analyze_file` and
`analyze_signal`:

```python
r = sonara.analyze_file("track.mp3", features=["rhythm_levels"])

r['rhythm_level_double_ratio']        # eighth-note (double-tempo) level against the beat: >= 0, or None
                                      # (0 = nothing regular between the beats, about 1 = eighths as strong as the beats)
r['rhythm_level_one_and_half_ratio']  # one-and-a-half level (triplets, shuffle, 3 against 2): >= 0, or None
r['rhythm_level_confidence']          # 0..1: how well the onset curve repeats at the beat period of `bpm`
```

The onset curve is cut into frames of 8 s every 0.5 s (Peeters 2011). Each
frame has its mean removed and is autocorrelated; the result, divided by its
value at lag zero, is read at the lags `T/2`, `2T/3` and `T`, where `T` is the
beat period at the track's final `bpm`, and averaged over the frames. The two
ratios divide the readings at `T/2` and at `2T/3` by the one at `T`, which is
itself the confidence. Neither ratio has an upper bound. No parameter was
fitted to data. When the feature is computed all three keys are present: the
confidence is always a number (`0` when nothing can be measured), and the two
ratios are `None` when the feature abstains (no tempo, a track shorter than
8 s, or nothing repeating at the beat period). On synthetic drum patterns a
pulse without eighths reads `0` on the double ratio and one with eighths about
1; the one-and-a-half ratio reads `0` on straight rhythms, about 0.4 on a
shuffle and 0.6–0.9 on triplets.

Limitations (the sources of every parameter and all measured numbers are in
[docs/consumer-contract.md](docs/consumer-contract.md)):

- The values are counted from `bpm`: a tempo error, a tempo on another
  metrical level or a tempo range (`bpm_min`/`bpm_max`) changes them. Analyze
  a library with one range.
- Compare values only between analyses at one sample rate.
- Read the ratios together with the confidence: near zero confidence they are
  a ratio of two small numbers.
- The one-and-a-half ratio is zero on most straight tracks.
- The values were checked against MIDI on drum recordings, not against
  listeners.
- The half-tempo level (half-time) is not measured by this feature.

### Stereo field (opt-in)

How much of the energy lies in the difference between the left and the right
channel, overall and below 150 Hz, and how the two channels correlate over
time. It is **opt-in** — computed by `full` mode or an explicit request, not by
`compact` or `playlist` — and, like the loudness above, it is measured on the
input's own channels at their own sample rate: the channels of a file, or the
`(channels, samples)` array given to `analyze_signal`.

```python
r = sonara.analyze_file("track.flac", features=["stereo_field"])

r['stereo_side_ratio']        # share of the Side signal in the energy, 0..1
                              # (0 = identical channels, 0.5 = uncorrelated, 1 = antiphase)
r['stereo_side_ratio_low']    # the same below 150 Hz
r['stereo_correlation_mean']  # mean per-frame correlation of L and R, -1..+1
r['stereo_correlation_p05']   # 5th percentile of the per-frame correlation
```

- **`stereo_side_ratio`** — `½·(1 − 2·cov(L,R) / (var L + var R))` over the
  whole file, which is the energy of Side `(L − R)/2` divided by the energy of
  Mid `(L + R)/2` plus Side. The variances and the covariance have the means
  removed, so a constant offset in a channel does not change the value. `0`
  means identical channels, `0.5` uncorrelated channels of equal power or sound
  in one channel only, `1` antiphase (`R = −L`).
- **`stereo_side_ratio_low`** — the same after a 4th-order Butterworth low-pass
  at 150 Hz on both channels.
- **`stereo_correlation_mean`** — the Pearson correlation of L and R in frames
  of `2048/22050` s (about 93 ms) without overlap, averaged over the frames; an
  incomplete last frame is dropped.
- **`stereo_correlation_p05`** — the 5th percentile of the same frames (linear
  interpolation, as for the `_p10` fields).

The filter is set in Hz and the frame in seconds, so values are comparable
between inputs of different sample rates. Edge cases: one channel is measured as
`L = R` (shares `0`, correlations `+1`); more than two channels
get none of the four keys, because the layout is unknown. A share is absent
when `(var L + var R)/2` in its band is below −70 dB (silence, or nothing below
150 Hz for the low share). Frames in which the variance of both channels is
below −70 dB are left out of the correlation (a constant offset is not signal;
it is removed before the low-pass as well), a frame in which one channel has zero variance
counts as `0`, and both correlation keys are absent when no frame is left.
With the feature requested, a missing key means "undefined", not "not measured".

Limitations (the sources of every parameter are in
[docs/consumer-contract.md](docs/consumer-contract.md)):

- There is no standard for a correlation meter. The frame and the mean follow
  Ziemer 2023 (arXiv:2302.01090); the 5th percentile, the 150 Hz edge and the
  filter order are choices of this project. Published values for the same
  purpose range from 100 to 300 Hz.
- The width measure is the one of Tardieu et al. (DAFx 2011) in a bounded
  0..1 form; it is related to the side/mid ratio of De Man et al. (ISMIR 2014).
- The correlation is `+1` for identical channels and for plain panning
  (`R = a·L`) alike; the width in that case shows in `stereo_side_ratio`.
- `ffmpeg aphasemeter` computes a different quantity and does not match the
  correlation fields.
- Lossy coding (joint stereo) can change the side signal. On 10 MUSDB18-HQ
  mixtures MP3 at 128 kbit/s moved the four fields by at most 0.006, and at
  320 kbit/s by at most 0.001.
- Readings on the 150 MUSDB18-HQ mixtures (median, 10th–90th percentile):
  `stereo_side_ratio` 0.09 (0.02–0.19), `stereo_side_ratio_low` 0.04
  (0.004–0.11), `stereo_correlation_mean` 0.79 (0.55–0.93),
  `stereo_correlation_p05` 0.49 (0.02–0.82, below zero in 15 mixtures). The
  published reference agrees: De Man et al. give a side/mid ratio of
  0.101 ± 0.049 for finished mixes, a share of about 0.09.

### Structure & energy (opt-in)

Where things happen in a track — a time-resolved energy curve, section
boundaries, intro/outro, and a coarse 1-10 energy level. This is **opt-in**:
it is *not* part of the `compact` or `playlist` modes and is only computed by
`full` mode or when you explicitly request `features=["structure"]`, so those
two pipelines pay nothing for it.

```python
r = sonara.analyze_file("track.mp3", features=["structure"])

r['energy_level']          # Coarse intensity, 1-10 (spread across the range)
r['energy_curve']          # Per-window perceptual energy, 0-1
r['energy_curve_hop_sec']  # Seconds between curve samples (map index -> time)
r['intro_end_sec']         # Where the main part enters, kick and bass in full; 0 without an intro
r['outro_start_sec']       # Where the main part ends for good; the duration without an outro

for seg in r['segments']:  # Contiguous sections covering the whole track
    print(f"{seg['start_sec']:6.1f} - {seg['end_sec']:6.1f}s  "
          f"energy {seg['energy']:.2f}")
    seg['strength']        # How much the music changes at its start, 0-1, or None

# Map the energy curve to a timeline:
hop = r['energy_curve_hop_sec']
times = [i * hop for i in range(len(r['energy_curve']))]
```

Example output for a 3:42 electronic track:

```
Energy level 8/10
Segments     6
Intro end    0:18
Outro start  3:19

  12.4 -  30.1s  energy 0.41   (build)
  30.1 -  78.6s  energy 0.79   (drop)
  78.6 - 110.2s  energy 0.55   (breakdown)
 110.2 - 158.9s  energy 0.81   (drop)
 ...
```

**How it works.** The energy curve reuses the per-frame RMS, spectral centroid,
and bandwidth already computed by the pipeline (1 s windows, ~0.5 s hop) fed
through the same 0-1 perceptual-energy model. Boundaries are bar starts, the same
ones `downbeats` reports (the grid is computed for them but returned only with
`beatgrid`), chosen by the CBM segmentation of Marmoret, Cohen & Bimbot (TISMIR
2023) with the authors' constants: each bar is one vector of its log mel
spectrum, a section scores by how similar its bars are to their neighbours up to
7 bars away, lengths other than 8 bars cost a small penalty, and dynamic
programming picks the best split into sections of at most 32 bars. The sections
are phrase-sized, and a uniform stretch is cut too, typically every 8 bars;
`strength` tells such a cut from a real change. It compares the 4 bars on either
side of the boundary (Foote checkerboard novelty of the same bar similarities)
and reads 1 at the track's largest change; it is `None` for the first section,
within 4 bars of the track's ends, and with fewer than 16 bars. It separates
boundaries well on electronic music with a steady beat and hardly at all on pop
songs, where most of them read high. For the large sections of an electronic
track, keep the cuts with a `strength` of 0.3 or more (the peak threshold of
Automix, the code of Zehren et al.) and join the others to the section before
them. It is a guide, not a rule: one listener heard a change at 9 of 10 such cuts
and at 2 of 10 weaker ones. With
fewer than 16 bars the boundaries use classical self-similarity novelty (Foote)
instead: a per-window timbral descriptor (mean MFCC)
builds a cosine self-similarity matrix, a Gaussian-tapered checkerboard kernel
is slid down its diagonal to produce a novelty curve, and adaptive peak-picking
(min 8 s spacing) yields the cuts.

The intro ends where the main part enters: the first cut with a `strength` of 0.3
or more after which the power below 150 Hz (kick and bass) is above the track's
mean and higher than before the cut. The outro starts at the last such cut where
that low end falls again. Without one there is no intro (`0`) or no outro (the
duration), as on tracks with fewer than 16 bars. Times count from the start of
the file, so silence at the edges is part of the intro or outro (the opt-in
`silence` feature measures it). It is an estimate for electronic music: against
Rekordbox on 352 club tracks kept for this check the entry was right to a bar on
43% and the end on 41%. On a track with the full beat from the first second it can name a later
return of the bass. `energy_level` stretches the observed
0.25-0.60 mean-energy band (measured over a large commercial library) across 1-10 so real music spreads out instead of
clustering at 5-6.

### Opt-in extras

Three lightweight extras are **opt-in** — the `compact` and `playlist` modes
never compute them (performance-first policy), and they appear in the result
dict only in `full` mode or when you request them explicitly via
`features=[...]`. Request them alone or alongside other features.

#### Silence offsets — `features=["silence"]`

Leading/trailing silence duration in seconds, derived from the per-frame RMS the
pipeline already computes (pure arithmetic, effectively free — kept opt-in
so the `compact` and `playlist` results stay byte-for-byte unchanged).

```python
r = sonara.analyze_file("track.mp3", features=["silence"])
r['leading_silence_sec']    # e.g. 1.50  — silence at the start
r['trailing_silence_sec']   # e.g. 2.25  — silence at the end
```

A frame counts as silent when its RMS is below **-60 dBFS** relative to full
scale (amplitude `10^(-60/20) ≈ 0.001`). A small hysteresis rule (3 consecutive
frames) means an isolated loud click in an otherwise-silent lead-in does **not**
end the silence. Both values are clamped to `[0, duration_sec]`.

#### Key candidates — `features=["key_candidates"]`

Top-3 ranked key guesses as `(key, camelot, score)` tuples, mirroring the design
of `bpm_candidates`. Same 24-profile correlation as `key`; this exposes the
ranking instead of only the winner. The first entry always equals `key`.

```python
r = sonara.analyze_file("track.mp3", features=["key_candidates"])
r['key_candidates']
# [("A minor", "8A", 0.81), ("C major", "8B", 0.74), ("E minor", "9A", 0.52)]
```

`score` is the Pearson correlation against each key profile, clamped to `[0, 1]`
and in descending order; `camelot` is the Camelot-wheel code for harmonic mixing.

#### Vocal presence — `features=["vocalness"]`

A single **heuristic v2** score in `[0, 1]` for the prominence of vocal/broadband
energy — **changed semantics in 0.2.4** (the old v1 heuristic inverted on real
music, scoring distorted vocals low and solo instruments high). This is a rough
indicator, **not** a trained classifier.

```python
r = sonara.analyze_file("track.mp3", features=["vocalness"])
r['vocalness']   # e.g. 0.72
```

It measures how much energy fills the ~0.8–5.6 kHz **spectral valleys** (low
mid-band peak-to-valley contrast → high vocalness): voice and broadband/screamed
vocals fill the valleys, while clean solo pitched instruments leave them deep. It
therefore rises **harsh > clean > instrumental** (screamed metal ≈ 1.0, clean
singing mid, solo sax/flute/violin low). Known ambiguous cases: sparse
voice+piano ballads read mid-low, and a voice-mimicking solo violin reads
borderline. Treat it as a soft hint.

#### Mood — `features=["mood"]`

Four rough mood affinities in `[0, 1]` — `mood_happy`, `mood_aggressive`,
`mood_relaxed`, `mood_sad` — all populated together. These are **heuristic v1,
not an ML classifier**: weighted blends of scalars the pipeline already computed
(musical mode, tempo, brightness, energy, rhythmic density, dissonance,
dynamics), in the same spirit as `valence`/`acousticness`. The four are
correlated (a happy track tends to be un-sad) but are **not** constrained to sum
to 1. Treat them as coarse tags, not ground truth.

```python
r = sonara.analyze_file("track.mp3", features=["mood"])
r['mood_happy'], r['mood_aggressive'], r['mood_relaxed'], r['mood_sad']
# e.g. (0.71, 0.30, 0.55, 0.12)
```

#### Instrumentalness — `features=["instrumentalness"]`

A single **heuristic** score in `[0, 1]`, the inverse of the vocalness heuristic
(`1 - vocalness`, clamped): higher means less vocal-like / more instrumental.
**Heuristic v2, not an ML classifier** — **changed semantics in 0.2.4** (now
contrast-based, tracking `vocalness`); a soft hint, not a trained speech/vocal
detector.

```python
r = sonara.analyze_file("track.mp3", features=["instrumentalness"])
r['instrumentalness']   # e.g. 0.28
```

#### File metadata tags — `features=["tags"]`

Pass through the container/stream metadata (ID3v2, Vorbis comments, …) already
embedded in the file. Available on `analyze_file`/`analyze_batch` only — a bare
signal (`analyze_signal`) has no container, so it never carries tags.

```python
r = sonara.analyze_file("track.mp3", features=["tags"])
r['tags']
# {"title": "...", "artist": "...", "album": "...",
#  "genre": "Electronic", "year": 2024, "original_year": 1969, "track_no": 3}
```

Keys appear only when the file actually carries that tag: `title`, `artist`,
`album`, `genre` (strings), `year`, `original_year` and `track_no` (ints).
`year` is derived from the leading 4 digits of the file's date tag (`Date`/
`ReleaseDate`); `original_year` from the original-release-date tags (ID3v2.4
`TDOR`, ID3v2.3 `TORY`, `TXXX:originalyear`, Vorbis `ORIGINALDATE`) — on a
reissue or compilation `year` is the reissue date and `original_year` the true
original release year, so prefer `original_year` for era reasoning when present.
`track_no` is the leading integer of a `"3/12"`-style value. Tags come from **symphonia**-decoded containers
(FLAC/Vorbis, MP3/AAC ID3v2, MP4, …); **WAV** goes through a separate fast path
that carries no tags, so `.wav` inputs yield no `tags` values. Note that
`tags['genre']` is the *file's* metadata genre; sonara does not predict a genre.

### Batch analysis

Analyze entire music libraries in parallel using all CPU cores:

```python
import sonara
from pathlib import Path

files = [str(p) for p in Path("~/Music").rglob("*.mp3")]

# Optional progress callback: called as progress(done, total) after each file
# finishes (success or failure). `done` counts completions in completion order
# (not input order); a raising callback never aborts the batch.
results = sonara.analyze_batch(
    files, mode="playlist",
    progress=lambda done, total: print(f"\r{done}/{total}", end="", flush=True),
)

for r in results:
    if r.failed:            # a file that could not be decoded/read
        print(f"SKIP [{r['error_kind']}] {r['path']}: {r['error']}")
        continue
    print(f"{r['bpm']:5.0f} BPM | {r['energy']:.2f} energy | "
          f"{r['key']:>10} | {r['predominant_chord']:>4} | "
          f"{r['dissonance']:.3f} diss | {r['valence']:.2f} valence")
```

**Per-file error handling.** `analyze_batch` never raises on a single bad file —
essential when scanning large libraries. It always returns exactly one entry per
input path, in input order. A file that fails to decode yields a failure entry
(`r.failed` is `True`) carrying `path`, `error` (human-readable, including the
container/codec and underlying cause) and `error_kind` — a short stable category:
`"io"`, `"decode"`, `"unsupported_format"`, `"invalid_audio"`, `"insufficient_data"`,
or `"compute"`. (`analyze_file` on a single path still raises as before.)

Settings that apply to the whole call are checked before any file is read and
raise `ValueError`: an unknown `mode` or feature name, or `bpm_min` without
`bpm_max` (or an invalid range).

### Augmenting a cached analysis

`sonara.augment_analysis` recomputes named features onto a **copy** of a cached
result — a `TrackAnalysis`, or the same dict shape loaded back from JSON —
without re-running the whole pipeline. Features whose inputs are already on the
record (most scalar features, and the similarity embedding) are recomputed
**decode-free** from the cached fields alone; anything that genuinely needs the
waveform again is computed from `audio_path` in one targeted re-analysis at the
record's own `provenance["sample_rate"]`. The input is never mutated, fields you
did not ask about are never cleared, and unknown feature names raise
`ValueError` (no silent fallback).

```python
import json, sonara

cached = json.load(open("track.json"))            # a stored analyze_* result
r = sonara.augment_analysis(cached, ["mood"])     # decode-free from cached fields
r = sonara.augment_analysis(cached, ["aggression"], audio_path="track.mp3")

sonara.can_augment(cached, "mood")            # True → decode-free on this record
sonara.augment_blocker(cached, "aggression")  # e.g. "needs audio (...)" — or None
```

Whether a feature is decode-free is **per record** (it depends on which fields
that record actually carries), which is what `can_augment` / `augment_blocker`
answer. The static side is `sonara.feature_dependencies()` — the declared
per-feature dependency map, one dict per feature with its dependency `class`
(`"audio"`, `"frame_curves"`, `"scalars"`, `"embedding"`), the
`required_evidence` fields a decode-free recompute reads, and mode flags — so a
cache layer can plan what is refreshable without audio before touching any
record.

**Records written with an earlier schema need a fresh analysis.**
`ANALYSIS_SCHEMA_VERSION` is `8`, so `augment_analysis` rejects a record
written with schema 7 or earlier (`schema version mismatch`). A schema-7
record's stored chords, `loudness_lufs`, `replaygain_db` and the two
`embedding` dimensions built from them differ from a fresh run, and on a track
with silence or a fade so do `spectral_flatness_*`, `spectral_contrast_*`,
`acousticness`, `vocalness` and the `embedding` dimensions built
from the two spectral fields; `tempo_curve`, `tempo_variability`,
`grid_stability`, `time_signature`, `bpm_confidence` and the scores in
`bpm_candidates` differ too; a schema-6 record (0.3.6 or the
`v0.3.7-meteorburn.1` wheel) also differs in `bpm`, `beats` and `downbeats`.
Re-analyse such tracks.

### Duplicate detection (opt-in)

sonara can compute a compact acoustic **fingerprint** that identifies the *same
recording* across different encodings, bitrates and playback gains — the classic
"find duplicate files in my library" problem. It survives MP3/AAC re-encoding,
level normalization and a little extra leading silence, but is not meant to match
tempo- or pitch-shifted versions.

The fingerprint is **opt-in** (performance-first: the `compact` and `playlist`
modes do not compute it; `full` mode does). Request it with `features=["fingerprint"]`; the result then carries a
base64 `fingerprint` string and an integer `fingerprint_version`:

```python
import sonara

r = sonara.analyze_file("track.mp3", features=["fingerprint"])
r["fingerprint"]          # base64 string, ~8 sub-fingerprints/sec
r["fingerprint_version"]  # format version (int)
```

Compare any two fingerprints with `sonara.fingerprint_match`, which accepts either
the base64 strings or whole result dicts and returns a similarity in `[0, 1]`. A
score above **0.30** means "same recording" (duplicates typically score > 0.7,
unrelated tracks < 0.15):

```python
a = sonara.analyze_file("track.flac", features=["fingerprint"])
b = sonara.analyze_file("track_v0.mp3", features=["fingerprint"])
sonara.fingerprint_match(a, b)   # e.g. 0.98 → same recording
```

Find duplicates across a whole folder:

```python
import sonara
from pathlib import Path

files = [str(p) for p in Path("~/Music").expanduser().rglob("*.mp3")]
results = sonara.analyze_batch(files, features=["fingerprint"])

# Keep only successfully-analyzed tracks that have a fingerprint.
fps = [(f, r["fingerprint"]) for f, r in zip(files, results)
       if not r.failed and "fingerprint" in r]

seen, duplicates = [], []
for path, fp in fps:
    match = next((p for p, other in seen
                  if sonara.fingerprint_match(fp, other) > 0.30), None)
    if match is not None:
        duplicates.append((path, match))   # path is a duplicate of match
    else:
        seen.append((path, fp))

for dup, original in duplicates:
    print(f"DUPLICATE  {dup}\n     of     {original}")
```

The pairwise scan above is `O(n²)`; for very large libraries, bucket candidates
first (e.g. by rounded `duration_sec`) and only fingerprint-match within a bucket.

## Similarity & embeddings

sonara can produce a fixed-length **similarity vector** (a hand-crafted, 48-dimension embedding) for nearest-neighbor search over a music library — no ML dependency. It is assembled from features the pipeline already computes (MFCC timbre, chroma harmony, spectral shape, rhythm, dynamics, and tonal descriptors), each with **fixed, documented normalization** so vectors are comparable across tracks, machines, and library runs, provided the tracks were analysed at the same sample rate and with the same `bpm_min` / `bpm_max` range.

The vector is **opt-in** — the `compact` and `playlist` modes do not produce it; `full` mode does. Request it explicitly with `features=["embedding"]` (this also pulls in the playlist-level features it is built from):

```python
import sonara

r = sonara.analyze_file("track.mp3", features=["embedding"])
r["embedding"]          # list of 48 floats, each in [0, 1]
r["embedding_version"]  # layout version (int); compare only same-version vectors
```

Compare two tracks with `sonara.similarity(a, b)` — it returns a score in `0..1` (higher = more similar) and accepts either `TrackAnalysis` results or raw vectors:

```python
a = sonara.analyze_file("a.mp3", features=["embedding"])
b = sonara.analyze_file("b.mp3", features=["embedding"])
sonara.similarity(a, b)          # e.g. 0.65 for close neighbors; ~0.5 for unrelated tracks
sonara.similarity(a, a)          # 1.0 (identical)
sonara.similarity(a["embedding"], b["embedding"])  # raw vectors also work
```

`similarity` (and the lower-level `embedding_distance`) take a `profile=`
keyword selecting the comparison-time weight table: `"default"` is the
historical balanced metric, `"timbre"` makes spectral texture dominate and
demotes tempo/energy, so neighbors share *sonic style* rather than pace.
Profiles are applied at distance time and never change the stored vector — the
same persisted embeddings work with every profile. Unknown profile names raise
`ValueError`. `sonara.SIMILARITY_PROFILES` maps each profile name to its
weight-table version (the `"default"` profile's version aliases
`SIMILARITY_VERSION`; other profiles version independently):

```python
sonara.similarity(a, b, profile="timbre")  # sonic-texture neighbors
sonara.SIMILARITY_PROFILES                 # e.g. {"default": 2, "timbre": 1}
```

### Nearest-neighbor search over a library

```python
import sonara
from pathlib import Path

files = [str(p) for p in Path("~/Music").expanduser().rglob("*.mp3")]
library = sonara.analyze_batch(files, features=["embedding"])

def most_similar(query, library, k=5):
    scored = [
        (path, sonara.similarity(query, cand))
        for path, cand in zip(files, library)
        if cand is not query
    ]
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored[:k]

seed = library[0]
for path, score in most_similar(seed, library):
    print(f"{score:.3f}  {path}")
```

The metric is a **weighted, normalized Euclidean distance** (not cosine): all dimensions are non-negative and bounded to `[0, 1]`, where cosine is biased toward 1 — Euclidean stays discriminative, and per-dimension weights let timbre, harmony and tempo dominate over incidental dimensions like absolute loudness. Because loudness contributes little, the *same* track at a different gain still scores as highly similar. `sonara.similarity()` applies a calibrated stretch (measured on a large commercial library) so scores are interpretable: an unrelated pair lands near **0.5**, close neighbors **0.65+**, identical tracks **1.0**. The stretch is monotone in the raw distance, so nearest-neighbor rankings are unaffected. The hand-crafted vector sits behind `embedding_version`, so a learned (e.g. ONNX) embedding can later replace it behind the same field and API.

## Aggression components (opt-in)

Four components, measured from the signal with fixed formulas: two in `[0, 1]`
and two in the units of a hearing model. They are **opt-in**: computed by `full` mode or an explicit request, not by `compact`
or `playlist`.

```python
r = sonara.analyze_file("track.mp3", features=["aggression"])

r["aggression_forcefulness"]  # low crest factor, dense and strong onsets
r["aggression_harshness"]     # sharpness, acum (DIN 45692)
r["aggression_tension"]       # roughness, asper (ECMA-418-2)
r["aggression_rhythm"]        # onset density, danceability, even beat spacing
```

- **`aggression_forcefulness`** — the mean of three terms, each clamped to
  `[0, 1]`: `1 - crest / 20`, where `crest` is the median per-frame crest factor
  in dB; the number of strong onset frames per second divided by 15; and the
  median onset strength divided by 2. The onset strength is divided by its 90th
  percentile first.
- **`aggression_harshness`** — the sharpness of the sound in acum, by the
  stationary method of DIN 45692 over the Zwicker loudness of ISO 532-1: how far
  the loudness lies towards high frequencies. 1 acum is a narrow noise at 1 kHz.
  It has no upper limit; 60 ten-second clips of 30 club tracks read 0.7 to 2.1.
- **`aggression_tension`** — the roughness of the sound in asper, by clause 7 of
  ECMA-418-2:2025: fast beating of the level, about 20 to 300 times a second.
  1 asper is a 1 kHz tone at 60 dB fully modulated at 70 Hz. It has no upper
  limit; the same clips read 0.1 to 0.8.
- **`aggression_rhythm`** — the mean of `onset_density` divided by 12, the
  danceability, and the evenness of the beat intervals (one minus their
  coefficient of variation), each clamped to `[0, 1]`.

Harshness and tension describe the sound, not the emotion: neither was tested
against listeners' ratings of aggression or musical tension. They are measured on
the mono mix at the input's own rate, whatever the analysis rate. The hearing
models need a playback level, which a file does not have: every mix is played at
73 dB SPL, the level of one loudspeaker at -23 LUFS in EBU Tech 3343, so a louder
master does not change them. Both are 0 for silence and for less than 400 ms.
Against the open-source library `phonometry` 4.1.0 the 60 clips differ by at most
3.4 % in harshness (half of them under 0.03 %) and 1.2 % in tension.

Forcefulness and rhythm are measured at 22 050 Hz. At another analysis rate the
audio is resampled to 22 050 Hz for them alone; every other field stays at the
rate of the call. A tempo range (`bpm_min` / `bpm_max`) does not change any of
the four. The danceability the rhythm reads is not added to the result unless
requested.

## Tonal Analysis

Standalone tonal functions for detailed harmonic analysis:

```python
import sonara
import numpy as np

y, sr = sonara.load("track.mp3", sr=22050)
S = sonara.stft(y, n_fft=2048, hop_length=512)
power = np.abs(S) ** 2
freqs = sonara.fft_frequencies(sr=float(sr), n_fft=2048)

# HPCP — Harmonic Pitch Class Profile (Gomez 2006)
# More robust than energy-based chroma: uses spectral peaks + harmonic weighting
hpcp = sonara.hpcp(power, freqs)  # shape (12, n_frames)

# Chord detection from HPCP + beats
tempo, beats = sonara.beat_track(y=y, sr=sr)
chords = sonara.chords_from_beats(hpcp, list(beats))  # ["Am", "F", "C", "G", ...]
desc = sonara.chord_descriptors(chords, len(y) / sr)
print(f"Predominant: {desc['predominant_chord']}, "
      f"Changes: {desc['chord_change_rate']:.2f}/s, "
      f"Unique: {desc['n_unique']}")

# Dissonance — Sethares (1998) Plomp-Levelt model
diss = sonara.dissonance(power, freqs)  # mean dissonance (0-1)

# Or from specific peaks
d = sonara.dissonance_from_peaks([440.0, 466.16], [1.0, 1.0])  # minor 2nd
```

## Display

```python
import sonara
import sonara.display as display
import matplotlib.pyplot as plt

y, sr = sonara.load("track.mp3", sr=22050)
mel = sonara.melspectrogram(y=y, sr=22050.0)
mel_db = sonara.power_to_db(mel)

fig, ax = plt.subplots()
display.specshow(mel_db, x_axis='time', y_axis='mel', sr=22050, ax=ax)
plt.show()
```

## Performance

All arithmetic uses f32 precision (matching native decoder format), with a parallelized fused FFT pipeline where all features (spectral, tonal, contrast) are computed in a single pass per frame — eliminating redundant FFT computation and keeping data in L1 cache.

### Analysis pipeline benchmarks (Intel Core i7-11370H)

One mono signal at 22 050 Hz through `analyze_signal`, best of repeated runs.

| Mode | 10s track | 3-min track | Features |
|------|-----------|-------------|----------|
| `compact` | ~3 ms | ~61 ms | 11 core features |
| `playlist` | ~11 ms | ~213 ms | 30+ features |
| `full` | ~26 ms | ~481 ms | All features incl. time signature |

### Feature benchmarks (vs Python/librosa)

| Feature | Speedup |
|---------|---------|
| Mel spectrogram | ~3x |
| MFCC | ~3x |
| Beat tracking | ~4x |
| Onset detection | ~3x |
| Cold start (first call) | ~20-30x |
| **Batch analysis (parallel)** | **~5x** |

### Key optimizations

- **Fused single-pass pipeline** — one FFT per frame simultaneously produces mel, chroma, centroid, RMS, bandwidth, rolloff, flatness, spectral contrast, HPCP, and dissonance. No power spectrum matrix stored.
- **Pre-computed DCT matrix** — MFCCs use cached DCT-II coefficients (matrix multiply instead of per-element cos())
- **Sparse filterbanks** — both mel and chroma filterbanks skip zero entries (~97% sparsity for mel)
- **Partial sort for contrast** — uses O(n) selection instead of O(n log n) sort for percentile computation
- **Top-N peak detection** — spectral peaks sorted by magnitude for HPCP/dissonance, shared between both algorithms
- **f32 precision** — halves memory bandwidth vs f64, matches Symphonia's native decode format
- **Parallel FFT frames** — rayon parallelism across frames (for signals > 32 frames)
- **Fast 2:1 decimation** — half-band FIR filter for 44100-to-22050 Hz instead of full sinc resampling
- **Thread-local caches** — FFT plans, mel/chroma filterbanks, DCT matrix reused across calls

## Accuracy benchmarking

The benches in `sonara/benches/` guard *speed*. A separate two-layer harness guards *correctness* of tempo (and key) detection — catching octave errors (detecting ~0.5x/2x the true tempo) and near-miss drift that speed benchmarks can't see.

**Layer 1 — synthetic ground truth (runs in `cargo test`, no audio files):** `sonara/tests/bpm_accuracy.rs` synthesizes deterministic signals with exactly known tempo — click trains, kick patterns, and syncopated kick+offbeat-hat patterns (the classic half/double-tempo trap) — across a BPM spread covering the problem zones (60, 63, 70, 79, 85, 92, 100, 118, 126, 128.3, 140, 150, 160, 174, 192). It runs the pipeline's tempo detector and computes accuracy @ ±0.5 BPM, accuracy @ ±2%, octave-error rate, and median/p95 absolute error, asserting **zero octave errors** and a tight median error over the guarded subset.

```bash
cargo test -p sonara --test bpm_accuracy -- --nocapture   # full metrics report
cargo test -p sonara --test bpm_accuracy -- --ignored      # run known-failing cases
```

Tunable thresholds and the `KNOWN_FAILING` list (cases current `main` gets wrong, mirrored by `#[ignore]`d per-case tests) are grouped at the top of the file. The suite only measures — it never modifies detection logic — so it can be re-run to validate detector improvements.

**Layer 2 — external labeled corpus:** `sonara/examples/accuracy_eval.rs` evaluates the detector against a real labeled dataset (e.g. tracks tagged with Mixed In Key ground truth). It reads a CSV, analyzes every file in parallel, and prints the same metrics plus a worst-offenders table (top N by error, with 0.5x/2x octave flags) and key accuracy.

```bash
cargo run --release --example accuracy_eval -- labels.csv --mode playlist
```

CSV format (header optional, auto-detected; `key_ref` optional):

```text
path,bpm_ref,key_ref
/music/track01.mp3,128,A minor
/music/track02.wav,174,F# major
/music/track03.flac,90
```

Run `cargo run --example accuracy_eval -- --help` for all options (`--sr`, `--mode`, `--top`).

## API Reference

sonara provides 100+ audio analysis functions:

**Core Audio:** `load`, `stream`, `stft`, `istft`, `resample`, `to_mono`, `tone`, `chirp`, `clicks`, `autocorrelate`, `lpc`, `zero_crossings`, `mu_compress`, `mu_expand`

**Spectral Features:** `melspectrogram`, `mfcc`, `chroma_stft`, `tonnetz`, `spectral_centroid`, `spectral_bandwidth`, `spectral_rolloff`, `spectral_flatness`, `spectral_contrast`, `rms`, `zero_crossing_rate`, `poly_features`

**Tonal Analysis:** `hpcp`, `chords_from_beats`, `chords_from_frames`, `chord_descriptors`, `dissonance`, `dissonance_from_peaks`

**Rhythm:** `beat_track`, `onset_detect`, `onset_strength`, `onset_strength_multi`, `tempo`, `tempo_curve`, `tempo_variability`, `tempogram`, `fourier_tempogram`, `metrogram`, `detect_time_signature`, `plp`

**Pitch:** `yin`, `pyin`, `piptrack`, `estimate_tuning`, `pitch_tuning`, `salience`, `interp_harmonics`, `f0_harmonics`

**Transforms:** `cqt`, `vqt`, `icqt`, `hybrid_cqt`, `pseudo_cqt`, `griffinlim`, `griffinlim_cqt`, `phase_vocoder`, `iirt`, `reassigned_spectrogram`, `pcen`, `perceptual_weighting`

**Source Separation:** `hpss`, `harmonic`, `percussive`, `nn_filter`, `decompose_nmf`

**Effects:** `time_stretch`, `pitch_shift`, `trim`, `split`, `split_with_constraints`, `remix`, `melody_separate`, `preemphasis`, `deemphasis`

**Sequence Analysis:** `dtw`, `rqa`, `viterbi`, `viterbi_discriminative`, `viterbi_binary`, `recurrence_matrix`, `cross_similarity`, `path_enhance`

**Perceptual:** `energy`, `danceability`, `detect_key`, `valence`, `acousticness`

**Conversions (50+):** `hz_to_mel`, `mel_to_hz`, `hz_to_midi`, `midi_to_hz`, `note_to_hz`, `note_to_midi`, `hz_to_note`, `hz_to_octs`, `hz_to_svara_h`, `hz_to_svara_c`, `hz_to_fjs`, `fft_frequencies`, `mel_frequencies`, `cqt_frequencies`, `frames_to_time`, `time_to_frames`, frequency weighting (A/B/C/D/Z), notation helpers, and more

**Filters & DSP:** `mel` filterbank, `chroma` filterbank, `lfilter`, `filtfilt`, `sosfiltfilt`, window functions (Hann, Hamming, Blackman, Kaiser, Tukey, Gaussian)

**Pipeline:** `analyze_file`, `analyze_signal`, `analyze_batch`, `augment_analysis`, `can_augment`, `augment_blocker`, `feature_dependencies`

## Architecture

sonara is a two-crate Rust workspace:

- **`sonara`** — Pure Rust core library (~44,000 LOC)
- **`sonara-python`** — PyO3 bindings (~1,200 LOC)

```text
sonara/src/
  analyze.rs      — Analysis module: description and public names (compact/playlist/full modes)
  analyze/
    registry.rs   — Feature names, modes, what each feature depends on
    config.rs     — AnalysisConfig and the presets
    track_analysis.rs — TrackAnalysis (every result field), provenance, schema version
    input.rs      — analyze_file / analyze_channels / analyze_signal / analyze_batch
    tables.rs     — Cached filterbanks and tables of the pass
    frame_pass.rs — Per-frame loop of the fused pass
    pipeline.rs   — Track-level values and assembly of the result
    augment.rs    — Recomputing features onto a stored record
  perceptual.rs   — Energy, danceability, key detection, valence, acousticness
  mood.rs         — Mood heuristics (happy / aggressive / relaxed / sad)
  native_dynamics.rs — EBU R128 loudness, sample peak, crest factor, peak envelope
  loudness_ext.rs — True peak (dBTP), ReplayGain
  tonal.rs        — HPCP, chord detection, dissonance (Sethares 1998)
  beat.rs         — Beat tracking (Ellis 2007 DP algorithm), tempo candidates, BPM range
  beatgrid.rs     — Beat grid: first-beat offset, downbeats, grid stability
  rekordbox.rs    — The other grid presets (`grid_mode`): entry point, tempo range
  rekordbox/      — Their stages; high_precision/ holds madmom's downbeat network
  onset.rs        — Onset detection (spectral flux + peak picking)
  decompose.rs    — HPSS, NMF
  effects.rs      — Time stretch, pitch shift, trim, split
  segment.rs      — Recurrence matrix, cross-similarity, path enhancement
  structure.rs    — Energy curve, sections on bars (CBM; Foote novelty as fallback), intro/outro
  similarity.rs   — 48-dim similarity embedding + calibrated distance
  fingerprint.rs  — Gain-invariant acoustic fingerprint for duplicate detection
  vocal.rs        — Vocalness: the contrast-based formula in use, and the legacy v1 heuristic
  sequence.rs     — DTW, RQA, Viterbi, transition matrices
  core/
    audio.rs      — Audio module: description and public names
    audio/        — decode.rs (file reading), tags.rs, resample.rs (fast 2:1 decimation),
                    stream.rs, signal.rs (autocorrelation, LPC, test signals, mu-law)
    spectrum.rs   — STFT, CQT/VQT, phase vocoder, Griffin-Lim
    fft.rs        — FFT with thread-local plan caching
    pitch.rs      — YIN / pYIN pitch estimation
    harmonic.rs   — Harmonic salience, interpolation
    convert.rs    — Hz/mel/MIDI/note/SVara/FJS conversions, frequency weighting
  feature/
    spectral.rs   — Standalone mel, MFCC, chroma, centroid, bandwidth, rolloff, flatness, contrast
    rhythm.rs     — Tempogram, metrogram, time signature detection
    One file per feature of the analysis, named after the feature:
    aggression.rs, chroma.rs, contrast.rs, frame_basics.rs (centroid, RMS, bandwidth, rolloff,
    flatness), frame_stats.rs (frame statistics, dynamic range), hpss.rs, mel_bands.rs,
    mfcc.rs, rhythm_levels.rs, silence.rs, spectral_shape.rs, spectral_texture.rs,
    stereo_field.rs, tuning.rs, zero_crossing.rs
  dsp/
    windows.rs    — Window functions (Hann, Hamming, Blackman, Kaiser, Tukey, Gaussian)
    iir.rs        — IIR filters (lfilter, filtfilt, sosfiltfilt)
    extrema.rs    — Local maxima/minima detection
  filters.rs      — Mel/chroma filterbanks
```

## License

[MIT](LICENSE), except the network weights in `sonara/models/madmom`: CC BY-NC-SA 4.0, no commercial use. They are compiled into the library. See [THIRD-PARTY.md](THIRD-PARTY.md).
