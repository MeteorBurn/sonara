# Loudness, structure and similarity: how the values are computed

This page explains the methods behind loudness, dynamics, the stereo field, silence, sections, the
similarity vector, the fingerprint and the aggression components. Units, value ranges, key presence
and `None` conditions are in [result-fields.md](../result-fields.md). Call signatures are in
[python-api.md](../python-api.md).

The values come from three kinds of input:

| Measured on | Values |
|---|---|
| The input's own channels at their own rate, before any mixing or resampling | loudness, true peak, sample peak, crest factors, amplitude envelope, stereo field |
| The mono mix (mean of the channels) at the input's own rate | aggression components |
| The mono mix at the analysis rate (`sr` of `analyze_file`, `target_sr` of `analyze_signal`) | `dynamic_range_db`, silence, structure, similarity vector, fingerprint |

The first two rows do not change with the analysis rate. The third row does.

## Loudness

Fields: [`loudness`](../result-fields.md#loudness), and `loudness_lufs`, which is
[always present](../result-fields.md#always-present).

The measurement follows ITU-R BS.1770-5 and EBU R128 (EBU Tech 3341 and 3342).

1. **K-weighting.** Each channel passes through a high shelf and a high-pass filter. Their
   coefficients are derived again for the input's sample rate, as libebur128 does. At 48 kHz they
   equal the table in BS.1770.
2. **Energy.** The squared output is summed in 10 ms sub-blocks. The sub-block edges are rounded
   from the exact time, so the grid does not drift at 44.1 kHz.
3. **Channel sum.** The energies of the channels are added with the weights below. They are added,
   not averaged: the same signal in two channels reads 3 LU higher than in one.
4. **Level.** The loudness of a window is `-0.691 + 10 * log10(mean square)`.

| Value | Window | Step | Rule |
|---|---|---|---|
| `loudness_lufs` | 400 ms | 100 ms | mean energy of the gated windows |
| `loudness_momentary_max_db` | 400 ms | 10 ms | largest window |
| `loudness_short_term_max_db` | 3 s | 10 ms | largest window |
| `loudness_curve` | 3 s | 1 s | every window, the first at sample 0, floored at -70 LUFS |
| `loudness_range_lu` | 3 s | 100 ms | spread of the gated windows |

**Gating.** Integrated loudness drops windows at or below -70 LUFS. It then drops windows at or below
10 LU under the mean of those that are left. Loudness range uses the same -70 LUFS gate and a relative
gate of 20 LU. It is the 95th minus the 10th percentile of the remaining short-term levels.

**No level.** Digital silence, a signal shorter than 400 ms and a signal that stays below -70 LUFS
have no integrated loudness. `loudness_lufs` then reads -70, the absolute gate, because the field is
always present. The short-term values need 3 s of signal.

### Channel layout

The file's channel map is not read. The layout is inferred from the number of channels, in WAV order:

| Channels | Weights |
|---|---|
| 1 to 3 | 1.0 each |
| 4 | L 1.0, R 1.0, two rear channels 1.41 |
| 5 | L, R, C 1.0, two surround channels 1.41 |
| 6 | L, R, C 1.0, LFE excluded, two surround channels 1.41 |
| 7 or more | the mono mix, measured as one channel |

Past six channels the count does not say which channel is where, so no weights are applied. The mono
mix sums the energy of one channel only. Such a file reads lower than a stereo file with the same
content.

### True peak

True peak estimates the peak between samples. Each channel is interpolated at four times its rate with
a 48-tap windowed-sinc filter: 12 taps for each of the four phases, a Blackman window and unit gain at
DC for each phase. The result is the largest absolute value over all channels.

BS.1770 Annex 2 gives a coefficient table for 48 kHz. Sonara builds its own filter because it accepts
any sample rate. The original samples are part of the comparison, so true peak is never below sample
peak. All channels count, including the LFE and those of files with more than six channels.

### ReplayGain

`replaygain_db = -18 - loudness_lufs`. It is the gain that brings the track to -18 LUFS. A gain moves
the true peak by the same number of dB, so check the peak before applying a positive gain:

```python
import sonara

r = sonara.analyze_file("track.wav", features=["loudness"])

if "replaygain_db" in r:                      # absent when there is no integrated loudness
    gain_db = r["replaygain_db"]
    headroom_db = -1.0 - r["true_peak_db"]    # gain that puts the true peak at -1 dBTP
    gain_db = min(gain_db, headroom_db)
    factor = 10 ** (gain_db / 20)             # multiply the samples by this
    print(f"{gain_db:+.2f} dB, factor {factor:.3f}")
```

## Dynamics

Fields: [`native_dynamics`](../result-fields.md#native_dynamics),
[`amplitude_envelope`](../result-fields.md#amplitude_envelope),
[`dynamic_range`](../result-fields.md#dynamic_range).

**Sample peak** is the largest absolute sample over all channels, in dBFS.

**Crest factor** is peak over RMS, in dB. `crest_factor_db` divides the peak of the whole input by the
RMS of all samples of all channels. A sine reads about 3 dB and a square wave 0 dB.
`crest_factor_frame_mean_db` takes the crest factor of each envelope frame and averages the frames with
an RMS above -70 dBFS. The first value reacts to one loud moment in a quiet track. The second describes
the typical short stretch.

**Amplitude envelope** is the largest absolute sample over all channels in each frame, on a linear
scale. Frames last `2048 / 22050` s (about 93 ms) and are `512 / 22050` s apart (about 23 ms) at every
input rate. Frame `k` is centred at `k * hop`. The position of each frame is rounded separately, so the
grid does not drift. At an analysis rate of 22050 Hz these are the frames of the main pass.

**`dynamic_range_db`** is `20 * log10(p95 / p5)` of the frame RMS. It is a simple statistic without a
standard behind it, and it is not the loudness range:

| | `dynamic_range_db` | `loudness_range_lu` |
|---|---|---|
| Signal | mono mix at the analysis rate | own channels at their own rate |
| Frequency weighting | none | K-weighting |
| Window | 2048 samples, 512 apart | 3 s, 100 ms apart |
| Quiet parts | only frames with an RMS of 1e-10 or less are left out | gated at -70 LUFS and 20 LU below the mean |
| Percentiles | 5 and 95 | 10 and 95 |
| Responds to | gaps between beats, fades, near-silent stretches | level changes between passages |

A long fade or a quiet noise floor can raise `dynamic_range_db` a lot. The loudness range gates
much of that out.

## Stereo field

Fields: [`stereo_field`](../result-fields.md#stereo_field).

**Side share.** With Mid = `(L + R) / 2` and Side = `(L - R) / 2`, the share is the energy of Side over
the energy of Mid plus Side. It is computed over the whole input from the channel statistics:

```text
side_ratio = 0.5 * (1 - 2 * cov(L, R) / (var(L) + var(R)))
```

This is the width measure of Tardieu et al., `sigma(L - R) / sigma(L + R)`, in a form bounded to
0..1. The mean of each channel is removed, so a constant offset does not count as width.

| Input | Side share | Correlation |
|---|---|---|
| L = R | 0 | +1 |
| uncorrelated channels of equal power | 0.5 | 0 |
| sound in one channel only | 0.5 | 0 |
| R = -L | 1 | -1 |

`stereo_side_ratio_low` is the same share after a 4th-order Butterworth low-pass at 150 Hz.

**Correlation.** Pearson correlation of L and R in frames of `2048 / 22050` s without overlap. The mean
over frames and the 5th percentile are returned. An incomplete last frame is dropped. The low
percentile shows stretches with poor mono compatibility that the mean hides.

**Thresholds.** The silence limit is a variance of -70 dB (`1e-7`):

- A share needs the mean variance of the two channels to reach the limit. The low share applies the
  test after the filter, so it can be missing on a track with no bass.
- A frame is skipped when both channels are below the limit.
- A frame in which exactly one channel is constant counts as correlation 0.

One channel is treated as L = R. More than two channels are not measured, because the layout is
unknown.

The frame and the mean follow Ziemer. The silence limit and the zero for a constant channel follow
Essentia and the RTW 1260C meter. The 150 Hz edge, the filter order and the 5th percentile are choices
of this project: no published norm sets them.

## Silence

Fields: [`silence`](../result-fields.md#silence).

The measurement reads the RMS of the main pass: frames of 2048 samples, 512 apart, on the mono mix at
the analysis rate. A frame is sounding when its RMS is at least -60 dBFS (0.001).

Leading silence ends at the first of six sounding frames in a row. Trailing silence is measured the
same way from the end. If no such run exists, both values cover the whole track.

What to expect:

- Frames are centred on their time and overlap. A start can be reported up to about half a frame early
  (46 ms at 22050 Hz).
- A click of up to one hop (23 ms at 22050 Hz) does not end the silence. The frames overlap, so such a
  click reaches at most five of them (`2048 / 512 + 1`), one less than the rule needs.
- For the same reason, music made only of sounds that short, with silence between them, reads as silence.
- The total is counted in whole hops. On a fully silent input it can exceed the duration by up to one
  hop.
- Noise above -60 dBFS, such as the surface noise of a record, counts as sound.
- Channels that cancel in the mono mix read as silence.

## Structure

Fields: [`structure`](../result-fields.md#structure).

Sections are contiguous and cover the whole track. There are two methods. The first works on bars, the
second on time windows. Digital silence is one section under either method. A steady tone or steady noise
can still be cut, and because `strength` is relative to the track, such a cut can read 1.

### Boundaries on bars

This is the correlation block matching (CBM) segmentation of Marmoret, Cohen and Bimbot. It runs when
the track has at least 16 bars.

1. **Bars.** The bar starts come from the [beat grid](rhythm.md#beat-grid), whether or not `beatgrid`
   was requested. Only beats that were heard are used, not those the grid carries into an ending. The
   audio before the first and after the last bar start counts as a bar if it lasts at least half a
   median bar.
2. **Bar vector.** `ln(1 + P)` of the 128-band mel power, read at 96 equally spaced moments of the bar
   and scaled to unit length. Tempo changes do not misalign two bars.
3. **Similarity.** For two bars at distance `d`, `exp(-d^2 / (2 * std))`. `std` is the standard
   deviation of `d` over all pairs of bars in the track.
4. **Segment score.** The similarities of all pairs of bars at most 7 bars apart are summed, each pair
   counted twice, and divided by the segment's length. A length penalty is then subtracted.
5. **Best split.** Dynamic programming finds the segments of 1 to 32 bars with the highest total
   score. On a tie the longer segment wins.

The penalty is 0.04 times the factor below, in units of the best 8-bar score per bar:

| Length in bars | 8 | other multiples of 4 | other even lengths | odd lengths |
|---|---|---|---|---|
| Factor | 0 | 0.25 | 0.5 | 1 |

These constants are the authors'. The half-bar rule and the minimum of 16 bars are Sonara's. The input
also differs from the paper, which uses 80 mel bands and a hop of 32 samples.

**Why boundaries carry a strength.** The score compares only bars up to 7 apart. A uniform stretch can
therefore score better in pieces of 8 bars than as a whole, and it is cut although nothing changes.
`strength` tells such a cut from a real change. It compares the 4 bars before the boundary with the 4
bars after it. The calculation is Foote's checkerboard novelty on the bar similarities, with a Gaussian
taper of 2 bars, divided by the largest novelty in the track. It removes and moves no boundary.

`strength` is relative to the track: 1 is the largest change in this track, however small that change
is. It is `None` for the first section and within 4 bars of the ends. To get larger sections, keep the
boundaries with a strength of 0.3 or more:

```python
r = sonara.analyze_file("track.wav", features=["structure"])

starts = [
    s["start_sec"]
    for s in r["segments"]
    if s["strength"] is not None and s["strength"] >= 0.3
]
edges = [0.0, *starts, r["duration_sec"]]
print(list(zip(edges, edges[1:])))
```

### Fallback on time windows

With fewer than 16 bars, or when all bars are equally far apart, boundaries come from Foote novelty,
which needs no bars:

1. Mean MFCC in windows of 1 s, about 0.5 s apart.
2. Cosine similarity of the windows, after the track mean is removed.
3. A checkerboard kernel, 4 s to each side, slid along the diagonal of the similarity matrix.
4. Peaks above `mean + 2 * std` of the normalised novelty, and above 0.25.
5. At most 11 boundaries, at least 8 s apart and more than 4 s from the ends.

The kernel needs about 16 s of audio. A shorter input is one section. These sections have no
`strength`. The peak threshold was set to give a plausible number of sections, not from annotated
boundaries.

### Intro and outro

This is a threshold rule on the low end, not a trained detector.

1. Keep the boundaries with a strength of at least 0.3. They split the track into large parts.
2. Take the mean power below 150 Hz in each part and in the whole track.
3. `intro_end_sec` is the first boundary where the part after it is above the track mean and above the
   part before it.
4. `outro_start_sec` is the last boundary, after the intro, where the part before it is above the track
   mean and above the part after it.

The result is the point where kick and bass enter in full, and the point where they leave. If no
boundary fits, the intro end is 0 or the outro start is the duration. This is always the case for the
fallback method, because it has no strengths. The 0.3 threshold and the comparison with the track mean
come from Automix, the code of Zehren et al.

Times count from the start of the file, so silence at the edges belongs to the intro or outro.

## Similarity

Fields: [`embedding`](../result-fields.md#embedding). Functions:
[python-api.md](../python-api.md#similarity).

The vector is hand-crafted. It arranges 45 measurements of timbre, rhythm, dynamics and tonality in a
fixed order, each mapped to 0..1. No model is trained, and it does not learn what listeners find
similar.

Every mapping uses constant limits, never statistics of the track or of a collection. Vectors from
different runs are therefore comparable. In the table, `lin(a, b)` is a linear map of `a..b` to 0..1
with clamping, and `tanh(c, s)` is `0.5 + 0.5 * tanh((x - c) / s)`.

| Places | Content | Mapping | Weight, `default` | Weight, `timbre` |
|---|---|---|---|---|
| 0 | MFCC 0 (overall level) | `tanh(-180, 120)` | 0.4 | 0.6 |
| 1-5 | MFCC 1-5 | `tanh(0, 30)` | 1.0 | 2.0 |
| 6-8 | MFCC 6-8 | `tanh(0, 30)` | 0.8 | 1.6 |
| 9-12 | MFCC 9-12 | `tanh(0, 30)` | 0.6 | 1.2 |
| 13-24 | mean chroma, C to B | clamped to 0..1 | 0.7 | 0.5 |
| 25-30 | spectral contrast, 6 bands | `lin(0, 5)` | 0.7 | 1.6 |
| 31 | spectral centroid, Hz | `lin(500, 5000)` | 1.0 | 1.2 |
| 32 | spectral bandwidth, Hz | `lin(500, 4000)` | 0.8 | 1.0 |
| 33 | spectral rolloff, Hz | `lin(0, 8000)` | 0.8 | 1.0 |
| 34 | spectral flatness | `lin(0, 0.25)` | 0.8 | 1.0 |
| 35 | tempo, folded into 60..180 BPM | `log2(bpm / 60) / log2(3)` | 2.0 | 0.3 |
| 36 | onset density, per second | `lin(0, 12)` | 1.0 | 0.4 |
| 37 | unused | constant 0.5 | 0 | 0 |
| 38 | beat regularity, 1 - variation of the beat intervals | clamped to 0..1 | 0.6 | 0.3 |
| 39 | integrated loudness, LUFS | `lin(-40, 0)` | 0.3 | 0.1 |
| 40 | `dynamic_range_db` | `lin(0, 30)` | 0.6 | 0.3 |
| 41 | dissonance | clamped to 0..1 | 0.6 | 0.6 |
| 42 | chord changes per second | `lin(0, 4)` | 0.6 | 0.4 |
| 43, 44 | key on the circle of fifths, sine and cosine | `0.5 + 0.5 * x` | 1.0 | 0.4 |
| 45 | mode: major 1, minor 0 | none | 0.5 | 0.3 |
| 46, 47 | unused | constant 0.5 | 0 | 0 |

The circle of fifths puts C next to G and F, so keys a fifth apart in the same mode are close. Relative
keys are not: the circle uses the tonic alone, and the mode is a separate place. In the `default` profile
C major is as far from A minor as from F# major.

The tempo window spans more than one octave. Tempos inside it are not folded together: 75 and 150 BPM
read as different. The value also jumps at the edge, so 179 and 180 BPM are far apart.

### Distance and score

The stored vector is unweighted. Weights are applied when two vectors are compared:

```text
distance   = sqrt( sum(w[i] * (a[i] - b[i])^2) / sum(w[i]) )
similarity = clamp(1 - distance / 0.38, 0, 1)
```

The distance is Euclidean rather than cosine because all places are non-negative. Cosine values of such
vectors crowd near 1.

The score is a linear stretch of the distance. A distance of 0.38 or more scores 0, and sorting by
score or by distance gives the same order, apart from ties at 0. The scale 0.38 is twice the median
distance of random pairs in a music library, measured with weights that differ from the current ones.
Use the score for ranking. It is not a probability, and 0.5 is not a decision threshold.

### Profiles

A profile is a weight table. It never changes the stored vector, so one vector serves both.

- `default` balances timbre, harmony and rhythm. Tempo is the heaviest single place.
- `timbre` gives most weight to MFCC, contrast and the other spectral places. Tempo, key and loudness
  count little.

Both use the scale 0.38, which was measured for `default` only. Do not compare scores of different
profiles with each other. The weights and limits are design choices, not the result of a listening test.

### Making vectors comparable

- Request `features=["embedding"]`. It computes everything the vector needs, in any mode. `full` mode
  includes it.
- Use the same analysis rate, the same `bpm_min` and `bpm_max`, and the same `grid_mode` for all
  tracks. The spectral places depend on the rate. Tempo, beat regularity and chord changes depend on
  the tempo range and the grid preset.
- Compare only vectors with the same `embedding_version`. `sonara.similarity` checks this when both
  arguments are records that carry it. Bare vectors carry no version, so check it yourself.
- `sonara.SIMILARITY_PROFILES` gives the version of each weight table. Store it if you store scores.

**Missing evidence.** A record can be [augmented](../python-api.md#augmenting-a-stored-record) with
`embedding` without the audio only if it holds all the values the vector reads. Otherwise the call needs
the audio. In Rust, `similarity::embed` does not refuse: it fills missing values with fixed neutral ones
and returns a full vector, which may mean little.

The vector has no way to say "unknown". A silent track gets a complete vector, and a key detected with
low confidence counts as much as a certain one.

This example compares the two halves of one file:

```python
y, sr = sonara.load("track.wav", sr=22050)
half = len(y) // 2
a = sonara.analyze_signal(y[:half], sr=sr, features=["embedding"])
b = sonara.analyze_signal(y[half:], sr=sr, features=["embedding"])

print(sonara.similarity(a, b))
print(sonara.similarity(a, b, profile="timbre"))
print(sonara.embedding_distance(a["embedding"], b["embedding"]))
```

## Fingerprint

Fields: [`fingerprint`](../result-fields.md#fingerprint). Functions:
[python-api.md](../python-api.md#duplicate-detection).

The similarity vector asks whether two recordings sound alike. The fingerprint asks whether they are the
same recording.

1. Resample the mono mix to 11025 Hz. This drops the high frequencies, where lossy codecs differ most.
2. Take a 2048-point spectrum with a Hann window every 1378 samples, about 8 per second.
3. Sum the power in 33 bands, spaced logarithmically from 300 to 2000 Hz, and take the logarithm `L`.
4. For each of the 32 pairs of neighbouring bands, store one bit: the sign of the change in their
   difference since the previous frame.

```text
bit(t, m) = 1 if (L[t, m] - L[t, m+1]) - (L[t-1, m] - L[t-1, m+1]) > 0 else 0
```

Each frame after the first gives one 32-bit word. Python returns the words as base64.

**Matching.** One fingerprint is shifted against the other by up to 24 frames (about 3 s) either way. At
least half of the shorter one must overlap. The score uses the lowest share of differing bits, the bit
error rate (BER): `score = max(0, 1 - 2 * BER)`. Unrelated recordings differ in about half of the bits
and score near 0. A fingerprint of less than about 0.7 s is too short to match and scores 0 even against
itself.

| Difference between the files | Effect |
|---|---|
| Gain | nearly none: a constant gain cancels in the differences |
| Fixed equalisation | small: a constant offset for each band cancels between frames |
| Lossy coding | small: only bits near the decision limit flip |
| Extra or missing start, up to about 3 s | handled by the shift; the score drops when the shift is not a whole frame |
| A longer offset, or an excerpt from the middle of a track | not matched |
| Changed tempo or pitch | not matched |

**Threshold.** The code documentation suggests a score above about 0.30 (BER below 0.35) for "same
recording". It records no evaluation on labelled duplicates behind that number. Check it on your own
files, and confirm matches in another way before deleting anything.

Fingerprints of digital silence are all zeros, so two silent files match with a score of 1. Matching
compares one pair at a time. For a large collection, narrow the candidates first, for example by
duration.

```python
y, sr = sonara.load("track.wav", sr=22050)
a = sonara.analyze_signal(y, sr=sr, features=["fingerprint"])
b = sonara.analyze_signal(y * 0.5, sr=sr, features=["fingerprint"])

print(sonara.fingerprint_match(a, b))    # close to 1: the same recording at half the level
```

## Aggression

Fields: [`aggression`](../result-fields.md#aggression).

The group holds two psychoacoustic measurements. They describe the sound. They do not judge genre, mood
or how aggressive the music is, and there is no combined score. Both can exceed 1.

| Field | Quantity | Unit | Reference sound |
|---|---|---|---|
| `aggression_harshness` | sharpness, DIN 45692 | acum | noise from 920 to 1080 Hz at 60 dB = 1 acum |
| `aggression_tension` | roughness, ECMA-418-2 | asper | 1 kHz tone at 60 dB, fully modulated at 70 Hz = 1 asper |

Both methods are ported from the open-source library phonometry 4.1.0.

**Playback level.** The hearing models need a sound pressure level, which a file does not have. Sonara
measures the integrated loudness of the mono mix and scales it to 73 dB SPL. That is the level of one
loudspeaker for programme at -23 LUFS in EBU Tech 3343. For a single track it is an assumption. As a
result, a louder master with the same sound reads the same. The free-field version of the ear models is
used.

**Rate.** The mono mix is resampled from the input's own rate to 48 kHz. The analysis rate has no
effect. A low input rate does: content above half that rate is missing, so sharpness reads lower.

### Harshness: sharpness

1. Average the power spectrum over the whole track and derive the levels of 28 third-octave bands, from
   25 Hz to 12.5 kHz.
2. Compute the specific loudness along the Bark scale with the Zwicker method of ISO 532-1.
3. Take the centre of gravity of that loudness. Above 15.8 Bark an extra weight,
   `0.15 * exp(0.42 * (z - 15.8)) + 0.85`, emphasises high frequencies.
4. Multiply by 0.108, the constant that makes the reference sound read 1 acum.

A higher value means the loudness lies further towards high frequencies. It is one value from the
average spectrum of the track, so loud passages dominate and changes over time are not visible. The
band levels come from an averaged spectrum and not from filtered signals, which is where the port
differs from phonometry.

### Tension: roughness

Roughness is the sensation of fast level fluctuation.

1. Split the signal into 53 auditory bands and take their envelopes in blocks of 16384 samples (341 ms),
   4096 apart.
2. Find the modulation peaks in the spectrum of each envelope and weight them by modulation rate and
   band.
3. Combine the bands into roughness over time, 50 values per second, with a fast rise and a slow fall.
4. Drop the first 16 values (0.32 s), while the filters settle, and take the 90th percentile.

The result describes the rough parts of the track, not its average. The optional entropy weighting of
the standard is not applied. Two steps differ from it, for speed: the ear and auditory filters are
applied in the frequency domain, and the RMS of a band stands for the RMS of its half-wave rectified
form, which is the same for a symmetric waveform.

**No abstention.** Both fields are 0, not `None`, when the mono mix has no integrated loudness: silence,
less than 400 ms, or a level below -70 LUFS. Two channels that cancel in the mix also give 0, although
`loudness_lufs`, which is measured on the channels, reads a normal level.

## Limits

- **Loudness:** the channel layout is inferred from the channel count. A file with an unusual channel
  order gets wrong weights.
- **Very low input rates:** below about 3.4 kHz the K-weighting filter is not valid. Loudness and the
  aggression components have no meaning there.
- **Stereo field:** correlation is +1 for identical channels and for plain panning (`R = a * L`) alike.
  The side share shows the difference.
- **Stereo field and codecs:** lossy coding with joint stereo can change the side signal slightly.
- **Section boundaries** follow the bars. If the tempo, the meter or the first beat of the bar is
  wrong, they are wrong too. See the [limits of the beat grid](rhythm.md#limits).
- **Pop music:** sections and `strength` are weaker there than on electronic music with a steady beat.
  Most boundaries of a pop song read as strong, so the 0.3 threshold separates little.
- **Section names:** sections carry no labels such as verse or chorus, and repeats are not linked.
- **Intro and outro:** the rule looks for a rise and a fall of the low end. On a track that starts with
  the full beat it can report a later return of the bass as the end of the intro. It does not
  distinguish a kick alone from a kick with bass.
- **Similarity and gain:** a level change moves places 0 and 39 directly. It can also change others if
  it tips an ambiguous tempo to another reading. The same recording at another level therefore scores
  below 1.
- **Similarity and errors:** an error in tempo or key moves the vector. Tempo is the heaviest place of
  the `default` profile.
- **Fingerprint:** it identifies a recording, not a composition. Covers, live versions and remixes are
  different recordings.
- **Aggression:** the hearing models were made for technical sounds. Neither value was tested against
  listeners' ratings of music.

## Sources

Loudness and dynamics:

- ITU-R BS.1770-5: K-weighting, gating and channel weights. BS.1770-4, Annex 2: true peak.
- EBU R128, with EBU Tech 3341 (momentary and short-term loudness) and EBU Tech 3342 (loudness range).
- libebur128: filter coefficients for any sample rate, and the percentile index of the loudness range.

Stereo field:

- Tardieu et al., DAFx 2011, equation 3: width measure.
- De Man et al., 2014: the related side/mid ratio.
- Ziemer 2023, [arXiv:2302.01090](https://arxiv.org/abs/2302.01090): correlation frame and mean.
- Essentia `FalseStereoDetector` and the RTW 1260C manual: silence limit and the zero for a channel
  without variance.

Structure:

- A. Marmoret, J. E. Cohen, F. Bimbot: Barwise Music Structure Analysis with the Correlation
  Block-Matching Segmentation Algorithm. TISMIR, 2023,
  [arXiv:2311.18604](https://arxiv.org/abs/2311.18604). Code: `as_seg` 0.1.12.
- J. Foote, 2000: checkerboard novelty.
- Zehren, Alunno, Bientinesi, 2020, [arXiv:2007.08411](https://arxiv.org/abs/2007.08411), and their code
  [Automix](https://github.com/MZehren/Automix): the 8-bar kernel, the 0.3 threshold and the rule for the
  main part.
- Vande Veire, De Bie, 2018: Gaussian taper of the kernel.
- Peeters, Papadopoulos, 2011: the 150 Hz edge of the kick and bass band.

Aggression:

- [phonometry](https://github.com/jmrplens/phonometry) 4.1.0, the ported implementation. License text:
  [THIRD-PARTY.md](../../THIRD-PARTY.md).
- DIN 45692:2009 (sharpness) and ISO 532-1:2017 (Zwicker loudness), as implemented by phonometry.
- ECMA-418-2:2025, 4th edition, clause 7: roughness.
- Fritsch and Butland: the monotone interpolation of roughness between blocks.
- EBU Tech 3343, clause 9: playback level.

The code records no published source for the -18 LUFS reference of `replaygain_db`, the percentiles of
`dynamic_range_db`, the silence threshold, the constants of the fallback
segmentation, the limits and weights of the similarity vector, or the design and threshold of the
fingerprint.
