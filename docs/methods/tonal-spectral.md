# How tonal and spectral values are computed

This page explains the steps behind the spectral summaries, MFCC, chroma, key, chords and
dissonance. Units, ranges, key presence and the conditions for `None` are in the [result
reference](../result-fields.md).

## Frames and spectra

All values on this page come from one pass over the mono mix at the analysis rate.

| Parameter | Value |
|---|---|
| Window | periodic Hann, 2048 samples |
| FFT size | 2048, giving 1025 bins |
| Hop | 512 samples |
| Padding | 1024 zeros before and after the signal, so frame `t` is centred on sample `t * 512` |
| Number of frames | `1 + floor(samples / 512)` |

The RMS and the zero crossings of a frame are taken from the same samples without the window.

The sizes are fixed in samples. The resolution therefore depends on the analysis rate:

| Analysis rate | Frame length | Hop | Bin spacing |
|---|---|---|---|
| 22 050 Hz (default) | 92.9 ms | 23.2 ms | 10.8 Hz |
| 44 100 Hz | 46.4 ms | 11.6 ms | 21.5 Hz |
| 48 000 Hz | 42.7 ms | 10.7 ms | 23.4 Hz |

Below, `X[k]` is the FFT of one frame, `f[k]` the frequency of bin `k`, `|X|` the magnitude and
`|X|^2` the power.

### Which frames count

Silence has no meaningful spectrum, so the frames that enter a track value differ by group.

| Values | Frames |
|---|---|
| RMS, centroid, bandwidth, rolloff, frame-wise zero crossings, mel bands, MFCC, chroma, dissonance | all; a silent frame counts as 0, in the mel bands as the floor value, in MFCC 0 as `sqrt(128)` times that floor |
| flatness, contrast | sounding frames: RMS above 0 and within 60 dB of the loudest frame |
| `spectral_shape`, `spectral_texture` | the frames where each value is defined, digitally silent ones left out |
| tuning | frames with at least one voting peak |

Long silence at the start or end therefore lowers the mean RMS, centroid, bandwidth, rolloff, chroma,
dissonance, mel bands and MFCC 0.

### Standalone functions

The analysis does not call the standalone functions, but these compute the same frame values with
their defaults: `melspectrogram`, `mfcc`, `chroma_stft`, `spectral_centroid`, `rms`, and `hpcp` and
`dissonance` on the power spectrogram of `stft`.

- Averaging `mfcc`, `chroma_stft`, `spectral_centroid` and `rms` over frames gives the values of the
  analysis, up to rounding.
- `melspectrogram` returns power: apply `power_to_db` before averaging to get `mel_bands_mean`.
- `dissonance` already returns the mean of the track.
- `hpcp` gives the frames that the chords are made from.

```python
import sonara

y, sr = sonara.load("track.wav", sr=22050)
r = sonara.analyze_signal(y, sr=sr, features=["chroma", "mfcc"])

chroma = sonara.chroma_stft(y=y, sr=sr)          # (12, frames)
mfcc = sonara.mfcc(y=y, sr=sr, n_mfcc=13)        # (13, frames)
print(abs(chroma.mean(axis=1) - r["chroma_mean"]).max())
print(abs(mfcc.mean(axis=1) - r["mfcc_mean"]).max())
```

The standalone `mfcc` returns 20 coefficients by default. Bandwidth, rolloff, flatness and contrast
have standalone functions in Rust only (`feature::spectral`).

## Spectral features

### Centroid, bandwidth, rolloff

```text
centroid  = sum(f * |X|) / sum(|X|)
bandwidth = sqrt(sum(|X| * (f - centroid)^2) / sum(|X|))
rolloff   = the lowest f[k] at which the sum of |X| from bin 0 reaches 85% of the total
```

All three weight the bins by magnitude, not by power. The rolloff is thus 85% of the summed
magnitude, not of the energy.

### Flatness

```text
flatness = geometric mean(P) / arithmetic mean(P)       P = max(|X|^2, 1e-10)
```

Noise gives values towards 1, a few strong partials values towards 0. The floor would make a silent
frame perfectly flat, so only sounding frames count.

### Contrast

Six bands with equal ratios between their edges run from 200 Hz to half the analysis rate. In each
band the magnitudes are sorted. The value at the 2% position is the valley, the value the same
distance from the top is the peak:

```text
contrast[band] = log10(peak) - log10(valley)
contrast[6]    = log10(mean(|X|))                       the last value: level, not contrast
```

In a band with fewer than 50 bins these are simply the smallest and largest magnitude. The band
edges depend on the analysis rate.

### Zero crossings

`zero_crossing_rate` counts sign changes over the whole signal and divides by its length in
samples. Only its standard deviation is measured on frames.

### Spectral shape

| Value | Definition |
|---|---|
| skewness | `sum(abs(X) * (f - centroid)^3) / sum(abs(X)) / bandwidth^3` |
| excess kurtosis | `sum(abs(X) * (f - centroid)^4) / sum(abs(X)) / bandwidth^4 - 3` |
| slope | line fitted by least squares to the mean power in dB of octave bands, against `log2` of their centres |
| decrease | `sum over k >= 1 of ((abs(X[k]) - abs(X[0])) / k) / sum over k >= 1 of abs(X[k])` |

The slope uses octaves centred on 62.5, 125, ... 8000 Hz, cut off at half the analysis rate. White
noise has a slope of 0 dB per octave and pink noise about -3.

### Spectral texture

Here `p = |X| / sum(|X|)` is the spectrum normalised to a sum of 1, so these values do not depend
on the level.

| Value | Definition |
|---|---|
| flux | `sqrt(sum(max(0, p_now - p_before)^2))`, for two neighbouring frames that are both not silent |
| crest | `max(abs(X)) / mean(abs(X))` |
| entropy | `-sum(p * ln(p)) / ln(number of bins)` |
| irregularity | `sum((a[i+1] - a[i])^2) / sum(a[i]^2)` over the magnitudes `a` of the spectral peaks, in order of frequency |

The peaks are the [ones used for chords](#chords). Irregularity needs at least two. The flux is not
the onset envelope, which is a [separate curve](rhythm.md#onsets) on dB mel bands.

## Frame statistics

The suffix of a result key says how the frame series was summarised. Not every feature has every
statistic. The [reference](../result-fields.md) lists what exists.

| Suffix | Meaning |
|---|---|
| `_mean` | arithmetic mean |
| `_std` | population standard deviation (divided by `n`) |
| `_delta_mean` | mean absolute change from one frame to the next |
| `_p10`, `_p90` | 10th and 90th percentile, with linear interpolation |
| `_iqr` | 75th minus 25th percentile |

A statistic uses the same frames as the mean of its feature. For flatness and contrast that means
the sounding frames.

`_delta_mean` depends on the hop in seconds, so it changes with the analysis rate.

`dynamic_range_db` is also a statistic of the frame RMS. It is described under
[Dynamics](loudness-structure-similarity.md#dynamics).

## Mel bands and MFCC

128 triangular filters are spaced evenly on the Slaney mel scale from 0 Hz to half the analysis
rate. That scale is linear below 1 kHz and logarithmic above. Each filter is divided by its width,
so that wide filters do not collect more energy. The filters are applied to the power spectrum and
the result is converted to dB:

```text
dB = 10 * log10(max(mel power, 1e-10))
dB = max(dB, loudest cell of the track - 80)
```

`mel_bands_mean` and `mel_bands_std` are taken over the dB values, so the mean is not the dB of the
mean power. The mean of dB also reads narrow bands, the low ones, slightly lower than wide ones with the
same energy. `mel_bands_floor_db` is the lowest value a cell can have on this track. A band whose
mean lies at it or just above holds nothing. A gain moves every mean and the floor by the same number
of dB and leaves the standard deviations as they are.

The MFCC are the first 13 coefficients of the orthonormal DCT-II of the 128 dB values of a frame.
Coefficient 0 follows the overall level. No liftering is applied. `mfcc_mean` is therefore the same
transform of `mel_bands_mean`.

## Chroma and tuning

### Chroma

A filterbank distributes the power of each bin over the 12 pitch classes, C first, with A4 = 440
Hz:

1. A bin counts for each class by a Gaussian of its distance in semitones. The Gaussian widens
   where one bin covers more than a semitone, so a bass bin feeds every class it spans.
2. The weights of a bin are scaled to a sum of 1.
3. A second Gaussian over octaves, centred on 880 Hz with a standard deviation of two octaves,
   reduces very low and very high bins. Without it, broadband energy in the high bins would flatten
   the chroma at high analysis rates.

Each frame is then divided by its largest class. As a result a quiet frame counts as much as a loud
one in `chroma_mean`.

### Tuning

`tuning_offset_cents` tells how far the track lies from A4 = 440 Hz, after Dressler and Streich
(2007).

1. In each frame, the 10 strongest local maxima between 150 and 5000 Hz vote. Peaks 80 dB or more
   below the strongest bin of the frame are skipped. A parabola on the logarithm of the magnitude
   refines their frequency.
2. The distance of a peak to the semitone grid is turned into an angle, one semitone being a full
   turn. The peaks are added as vectors with the weight `sqrt(|X|)`.
3. The angle of the total gives the offset. Its length divided by the sum of the weights gives
   `tuning_confidence`: 1 when all peaks agree, near 0 when they are spread evenly.

A mean on a circle is needed because +50 and -50 cents are the same tuning. The offset is `None`
below a confidence of 0.08, or below `1.5 / sqrt(voting frames)` where that is higher, which is the
case under 352 frames (about 8 s at the default rate). With few frames, noise would pass the fixed
limit by chance. Strong vibrato lowers the confidence.

The offset is only reported. Chroma, key and chords keep assuming 440 Hz.

`sonara.estimate_tuning` is a simpler method, the one of librosa: the fullest step of a histogram of
the deviations, without weights and without a confidence. It takes the spectral peaks between 150 and
4000 Hz that exceed a tenth of the loudest peak of their frame and are not below the median of those.
It returns a fraction of a semitone, not cents.

## Key

The mean chroma is compared with 24 profiles, one for each major and minor key. The comparison is
the Pearson correlation, as in the Krumhansl-Schmuckler method. The profiles are Temperley's, not
Krumhansl's; the code prefers them because they were derived from a corpus.

```text
r(key)         = Pearson correlation of chroma_mean with the profile of that key
key            = the key with the largest r
key_confidence = clamp((r_best - r_second) / |r_best|, 0, 1)
```

`key_confidence` is thus the lead over the runner-up. It can be small even for a clear key, because
relative and neighbouring keys share most of their notes. `key_candidates` gives the three best
keys with `r` itself as the score, limited to 0 to 1. The two numbers are not on the same scale.
The first candidate is always `key`.

`key_camelot` is the same key in Camelot notation. Note names always use sharps.

A track without any chroma reads `C major` with a confidence of 0, so check the confidence before
using the key.

## Chords

Chords come from a harmonic pitch class profile (HPCP), not from the chroma. It uses only spectral
peaks and so ignores most of the noise between them.

1. The peaks of a frame are the local maxima of `|X|` between 40 and 5000 Hz, refined with a
   parabola. The 50 strongest are kept.
2. A peak at frequency `f` counts for `f`, `f/2`, `f/3` and `f/4`, because it may be a harmonic of
   any of them. Those below 20 Hz are skipped. The weights are 1, 1/2, 1/3 and 1/4, multiplied by the
   squared peak magnitude.
3. Each contribution goes to the nearest semitone, multiplied by `cos(pi * d)`, where `d` is the
   distance in semitones. A note midway between two semitones adds nothing.
4. The 12 values of a frame are scaled to a sum of 1.

The profile is averaged between consecutive beats, with one more segment before the first beat and
one after the last. Each segment takes the label of the most similar of 24 templates by cosine
similarity. A template has a 1 on the three notes of a major or minor triad and a 0 elsewhere.

`chord_sequence` has one label per segment. `chord_events` merges equal neighbours and adds times.
`chord_change_rate` is the number of label changes divided by the duration. `predominant_chord` is
the most frequent chord, `"N"` left out; a tie goes to the first in alphabetical order.

The segments follow `beats`, so a [grid preset](rhythm.md#grid-presets) or a BPM range changes the
chords. A track without beats has none.

`sonara.hpcp` followed by `sonara.chords_from_beats` gives the same labels when it gets the same
beats. `sonara.chords_from_frames` cuts segments of equal length instead. Its default of 10 frames
is about 0.23 s at 22 050 Hz with a hop of 512.

## Dissonance

Two pure tones sound rough when they are close but not equal. The value is the average of that
effect over all pairs of the same 50 peaks, with the Plomp-Levelt curve in the form given by
Sethares:

```text
s = 0.24 / (0.0207 * f_low + 18.96)
d = exp(-3.5144 * s * (f_high - f_low)) - exp(-5.7564 * s * (f_high - f_low))

frame value = sum(a1 * a2 * d) / sum(a1 * a2)           over all pairs, a = peak magnitude
```

`dissonance` is the mean over all frames. A frame with fewer than two peaks counts as 0. The curve
`d` never exceeds about 0.18, so neither does the result, although it is formally limited to 0 to
1. Read it as a comparison between tracks, not as a share.

## Limits

- **Key.** One key is reported for the whole track, so a modulation is lost. Relative keys (C major
  and A minor) and keys a fifth apart are easily confused. Music without a tonal centre still gets
  a key.
- **Chords.** Only major and minor triads are known. Sevenths, suspended chords, power chords and
  bass lines are forced into one of them. There is no smoothing between segments, so the labels can
  flicker.
- **Chords in silence.** Only a segment without any peak, such as digital silence, is labelled `"N"`.
  Faint noise is still matched to a chord.
- **Tuning.** Chroma and HPCP assume 440 Hz. In a recording a quarter tone off, every note falls
  between two classes, and key and chords become unreliable. A large `tuning_offset_cents` is a
  warning of this.
- **Bass.** At the default rate a bin is 10.8 Hz wide, more than a semitone below about 180 Hz. Low
  notes are located poorly, more so at higher analysis rates.
- **Drums.** Chroma and HPCP do not separate drums from pitched instruments. A tuned kick can shift
  the key and the chords.
- **Dissonance.** The peaks have no loudness threshold, and noise and reverberation add peaks. The
  value describes roughness of the spectrum, not musical tension.
- **Analysis rate.** Band edges, rolloff, centroid, flatness and all frame statistics depend on it.
  Compare tracks only at the same rate.
- **Encoded files.** A lossy encoder removes the top of the spectrum. This can lower the flatness
  and the upper mel bands independently of the music.

## Sources

| Topic | Source |
|---|---|
| Mel scale and filter normalisation | Slaney's variant, as in librosa |
| Chroma filterbank | the soft assignment and octave weighting of librosa's `filters.chroma` |
| Frames that count as sounding | the 60 dB rule of librosa's `effects.split` |
| Quantiles | NumPy's default method |
| Spectral decrease | G. Peeters, Timbre Toolbox |
| Flux | Essentia's `Flux`, half-rectified with the L2 norm, on a spectrum with a sum of 1 |
| Entropy | normalised as in MIRtoolbox's `mirentropy` |
| Irregularity | Jensen |
| Tuning | K. Dressler, S. Streich, ISMIR 2007 |
| Key profiles | D. Temperley, "What's Key for Key?", 1999/2005 |
| HPCP | E. Gómez, 2006 |
| Dissonance | W. Sethares, "Tuning, Timbre, Spectrum, Scale", 1998, after Plomp and Levelt |

The other definitions on this page are stated as the code computes them.
