# How rhythm values are computed

This page explains the steps behind onsets, tempo, beats, the bar grid, the meter and the
percussive share. Units, ranges, key presence and the conditions for `None` are in the [result
reference](../result-fields.md).

Unless a section says otherwise, the analysis works on the mono mix at the analysis rate and on the
frames of the main pass: FFT size 2048, hop 512 ([Frames and
spectra](tonal-spectral.md#frames-and-spectra)). A frame index converts to seconds as `frame *
hop_length / sample_rate`, with both numbers taken from `provenance`:

```python
import sonara

r = sonara.analyze_file("track.wav", features=["bpm", "beats", "beatgrid"])
p = r["provenance"]
seconds = [f * p["hop_length"] / p["sample_rate"] for f in r["beats"]]
print(r["bpm"], seconds[:4], r["beat_times_sec"][:4])
```

`beats` are rounded to whole frames. `beat_times_sec` holds the same beats before that rounding.

## Onsets

An onset is a peak of the onset envelope, a curve that rises when energy appears in the spectrum.

1. The power spectrum of each frame goes through 128 mel bands (0 Hz to half the analysis rate) and
   is converted to dB, with everything more than 80 dB below the loudest cell raised to that level.
2. Each band is compared with the previous frame. Rises are kept, falls are set to zero, and the
   result is averaged over the bands (spectral flux):

   ```text
   onset[t] = mean over bands m of max(0, dB[m, t] - dB[m, t-1])
   ```

3. The curve is padded at the start so that a peak falls on the frame of the audible onset. The
   padding is one frame shorter than librosa's, which would place onsets one hop late.
4. The curve is divided by its maximum. A frame is an onset when it is the largest value within
   30 ms before it and one frame after it, and exceeds the mean of about 100 ms on each side by at
   least 0.07. The spans are rounded down to whole frames, one at least; the mean reaches one frame
   further after the peak than before it.

`onset_density` is the number of onsets divided by the duration.

`sonara.onset_strength` and `sonara.onset_detect` with their defaults do the same on a mono signal.
`sonara.onset_strength_method` adds three other curves (`"energy"`, `"phase"`, `"complex"`). The
analysis does not use them, and their padding is longer: at the default hop their peaks usually come
two frames later (one to three).

### The four envelopes

The analysis takes four curves from the same mel spectrogram. Each has its own use.

| Envelope | Bands | Scale | Used for |
|---|---|---|---|
| onset | all | dB | onsets, tempo candidates, rhythm levels |
| beat | centres below 3200 Hz | `ln(1 + power)` | placing the beats, and through them the choice of level and the reported tempo |
| low | centres below 200 Hz | dB | bar start, fallback only |
| mid | centres 200 to 800 Hz | dB | bar start, fallback only |

The beat envelope leaves out the upper bands so that beats follow kick, bass and snare body, not
off-beat hi-hats. The `ln(1 + power)` scale gives little weight to a rise in a band that stays
quiet. In dB a faint band can rise as much as a loud drum.

## Tempo

The tempo is found in two stages: autocorrelation proposes candidates, then the tracked beats
decide between them and give the final number.

### Candidates

The onset envelope is autocorrelated. Every whole-frame lag that corresponds to 30 to 300 BPM gets
a score:

```text
score(lag) = acf(lag) * scale * (1 + exp(-0.5 * log2(bpm / 120)^2))
```

`acf` is the lagged product of the envelope and `scale` makes the score independent of the track
length. The factor in brackets prefers tempi near 120 BPM and never more than doubles a score. The
five highest scores are reported as `bpm_candidates`. They are whole lags, so two neighbours of one
peak can both appear.

The best candidate becomes the *selected level*, with one exception. If it lies below 95 BPM and a
candidate at about 2 times (below 75 BPM) or 1.5 times its tempo (75 to 95 BPM) lies in the range
of roughly 115 to 150 BPM with a strong enough score, that faster candidate is selected.

### Choice of the level

The selected lag and up to five further autocorrelation peaks are refined to a fraction of a frame
with a parabola and limited to 30 to 320 BPM. Beats are tracked at each of them. Each level then
gets an evidence value:

```text
evidence = pair agreement + 0.75 * mean local score at the beats
```

Pair agreement is the share of beat pairs, 32 beats apart or fewer on short tracks, whose distance
is within one frame of the common distance. Another level replaces the selected one only under
these conditions:

- its evidence is higher by at least 0.25;
- it has at least 17 beats, and they keep its period to within 5%;
- its beat period is at least 0.28 s (about 214 BPM);
- it is not twice, half or another octave of the selected level.

One more rule compares levels in the ratios 4:3, 3:2 and 5:4 and their inverses. When the chosen
tempo is more than 0.15 BPM from an integer, a relative within 0.06 BPM of an integer wins if its
evidence is at most 0.15 lower. The reason is that music made in a sequencer usually has an integer
tempo.

### The reported number

`bpm_raw` is the period of the tracked beats, not the autocorrelation peak. The period is measured
between beats 32 apart, then refined on beats 64 and 128 apart, at sub-frame positions. The
autocorrelation value remains when there are fewer than 17 beats or the two differ by more than 5%.

If the measured tempo is within 0.03 BPM of an integer, the integer is tested as a constant grid
over the whole track. The stronger half of the beats is cut into four consecutive parts of at least
16 beats, so a track needs about 128 beats for this. When no part is more than 8.5 ms off the integer
grid, the track counts as *steady* and that integer is reported. The offset is taken modulo a quarter
beat: a section tracked on the off-beat does not count as drift.

`bpm` is `bpm_raw` doubled or halved until it lies in `bpm_min` to `bpm_max`, with a tolerance of
0.1% at the edges. In a range of just one octave, a halved tempo can stay slightly below `bpm_min`.
The range has no influence on the choice of the level, so it cannot repair a 3:2 or 4:3 error. When
folding changes the beat period, the beats are tracked again at the new one. The rules for a valid
range are in the [Python API](../python-api.md#tempo-range).

An envelope without any variation, such as digital silence, gives 120 BPM, no candidates and no
beats.

### `bpm_confidence`

```text
strength = s / (s + 1.2)                s = score of the best candidate
agree    = exp(-d / 0.10)               d = |log2(bpm / beats per minute counted)|, one octave ignored
density  = min(onset_density / 4, 1)
bpm_confidence = 0.50 * strength + 0.35 * agree + 0.15 * density
```

It says how strongly the envelope repeats, whether the beats fill the track at the reported tempo
and how many onsets there are. It does not say whether the tempo is right: a track with a clear
pulse read at half tempo also scores high.

### Standalone functions

`sonara.beat_track` runs the same choice of level and the same integer test, but on one envelope:
the broadband dB curve serves for tempo and beats alike. Its beats, and with them the tempo, can
differ from the analysis.

`sonara.feature.tempo` is a simpler estimator. It averages an autocorrelation tempogram over
windows of 384 frames, applies the same preference for 120 BPM and returns the best whole lag. It
tracks no beats.

## Beats

Beats are placed by dynamic programming (Ellis 2007) on the beat envelope.

1. The envelope is brought to zero mean and unit variance and smoothed with a Gaussian whose
   standard deviation is 1/32 of the beat period. The result is the *local score*.
2. Every frame `i` gets the best total of a beat sequence that ends there:

   ```text
   total[i] = local[i] + max over j of (total[j] - 100 * (ln(i - j) - ln(period))^2)
   ```

   where `j` runs from two periods to half a period before `i`. The penalty keeps the spacing close
   to the period.
3. The sequence is read back from the best frame of the last two periods. Beats at both ends with a
   local score under 1% of the maximum are dropped.
4. Each beat at a local maximum moves to the vertex of a parabola through its three neighbouring
   scores, by half a frame at most.
5. Between beats that sit on a clear onset, the number of beats is compared with the track's
   period. Where the tracker lost or gained one, for example in a breakdown, the beats in between
   are spaced evenly.

On a steady track (see [Tempo](#the-reported-number)) all beats are replaced by one constant grid
at the reported `bpm`, with the average phase of the tracked beats. That grid starts at the
beginning of the signal, leading silence included, and runs on to the trailing silence. Beats can
therefore lie where nothing sounds. The meter, the bar vote and `bpm_confidence` leave out the beats
after the last tracked one.

The Rust function `beat::plp` does not track beats. It takes one period for the whole signal from
the autocorrelation of the onset envelope and sets a pulse at every multiple of it, counted from
frame 0.

## Beat grid

`grid_offset_sec` is the time of the first beat, from its frame index.

`grid_stability` compares the intervals between neighbouring beats with their median:

```text
grid_stability = clamp(1 - MAD / median, 0, 1)      MAD = median(|interval - median|)
```

The intervals are taken between the sub-frame beats as tracked, before a steady track is put on a
constant grid. A sequenced track therefore reads slightly below 1. A few lost beats hardly change
the value, because it uses medians. Computing it from `beats` gives another number.

### Bar starts

A bar has three beats when the [meter](#time-signature) is found to be triple, and four otherwise.
The bar length does not depend on whether `time_signature` was requested.

Kick and snare patterns say little about which beat is the first of the bar, so the bar start is
taken from where the music changes. In club music a new section starts at a multiple of four bars
(Zehren, Alunno and Bientinesi 2020).

1. The beats are numbered on one constant grid, so that a lost beat leaves a gap and does not shift
   every bar after it. Two neighbouring downbeats can then be fewer or more than one bar of `beats`
   apart. A track whose tempo drifts is numbered in order.
2. Four descriptions of the spectrum are averaged between consecutive beats: all mel bands, the
   chroma, the mel bands below 200 Hz and those above 5 kHz.
3. For each description, a checkerboard kernel eight bars long slides along the self-similarity of
   the beats. The result (Foote novelty) is high where the sound before a beat differs from the
   sound after it.
4. For each of the 16 possible offsets within four bars (12 in triple meter), the root mean square
   of the novelty at the matching beats is computed. Each description votes for its best offset.
5. The offset with the most votes wins, ties going to the larger sum of scores.

`four_bar_starts` are the downbeats at the winning offset. `downbeats` are all beats at that offset
modulo one bar. There is one offset for the whole track.

The vote needs two four-bar periods, 32 intervals between beats in 4/4, and a change in at least
one of the descriptions. Otherwise the drums decide. The pair of opposite beats with the strongest
`low - mid` accent is taken as the kick, and the one with more low energy becomes the first beat.
In triple meter the beat with the strongest `low - mid` accent is taken directly. In that case
`four_bar_starts` is `None`.

The Rust functions `beatgrid::detect_downbeats` and `beatgrid::analyze_grid` are different again:
they take the bar position with the strongest broadband accents, which is often the snare.

## Time signature

The meter is found from how the sound of the beats repeats (Gouyon and Herrera 2003), on the mono
signal with its own frames of 20 ms every 10 ms.

1. Each beat except the first and last gets four values: the spread of the energy between the
   midpoints to its neighbours, the mean spectral flatness and the mean energy at 50 to 100 Hz
   within 60 ms of the beat, and the temporal centroid of its energy.
2. Each series is standardised and autocorrelated over lags of 1 to 8 beats in windows of 10 beats.
3. Duple lags are weighed against triple lags:

   ```text
   M = mean(acf[2], acf[4], acf[8]) - mean(acf[3], acf[6])      averaged over the four series
   ```

`M >= 0` gives `"4/4"` and `M < 0` gives `"3/4"`. The confidence is `|M|`, at most 1. When `|M|` is
not larger than 1.96 standard deviations of what random series of that length would give, the
answer is `"N/A"` and the confidence is kept. With fewer than 18 usable beats the answer is `"N/A"`
without a confidence. A pulse whose beats all sound alike can still get an arbitrary answer.

These are the only three answers. `"4/4"` stands for every duple or quadruple meter, 2/4 included.
`"3/4"` stands for triple ones, 6/8 tracked at the eighth note included. Meters of 5 or 7 are not
recognised.

`sonara.feature.metrogram` with `sonara.feature.detect_time_signature` is another method, based on
a Fourier tempogram. It names meters from 2/4 to 7/4 and never abstains. The analysis does not call
it.

## Grid presets

`grid_mode` chooses the algorithm that places the beats. It is independent of `mode`.

| `grid_mode` | Algorithm | Tempo of the track |
|---|---|---|
| `sonara` | the method described on this page | one number; the beats may drift |
| `normal` | band envelopes and drum patterns | constant |
| `dynamic` | band envelopes | follows changes |
| `high_precision` | band envelopes, then a neural network | constant |
| `high_precision_dynamic` | band envelopes, then a neural network | follows changes |
| `high_precision_auto` | band envelopes, then a neural network | constant or changing, as detected |

All except `sonara` reproduce the analysis of Rekordbox 7. The code is a port of the unofficial
project recordbox (MIT license), which is not affiliated with the maker of Rekordbox.

### What they read

The presets read the input's own channels at the native rate, not the resampled mono mix. A mono
input is used for both sides, and more than two channels are averaged. The stages run at 44.1 or 48
kHz. Other rates are converted first: multiples of 8000 Hz to 48 kHz, the rest to 44.1 kHz. A rate
that is not a multiple of 50 Hz, or outside 8 to 200 kHz, is an error. 11 025 Hz is one such rate.

For `analyze_signal` this means passing the signal at its original rate as `sr` and the analysis
rate as `target_sr`.

### Stages

`normal` and `dynamic`:

1. Six band filters with envelopes and peak picking produce beat candidates and a tempo per band.
2. The candidates give a tempo and a coarse grid.
3. A low-band envelope decides whether the grid sits on the off-beat and which beat is the first of
   the bar.
4. `normal` only: the tempo is refined in steps of 0.002 BPM and the grid is moved to the attacks.
   After folding into the BPM range, a last check on kick and snare patterns can move the grid to
   another subdivision and renumber the bars.

`high_precision` and its variants:

1. An older analyser finds a tempo and its beats, and tests whether the tempo changes.
2. madmom's downbeat network (Böck, Krebs and Widmer 2016) gives beat and downbeat probabilities
   every 441 samples. It hears one minute from where the track gets loud when the tempo is
   constant, and the whole track otherwise. A bar-pointer model turns them into beats and bars of
   four. It considers tempi from 70 to 180 BPM in audio analysed at 44.1 kHz and about 76 to 198
   BPM at 48 kHz.
3. Constant tempo: a grid at the older analyser's tempo, corrected where the network's beats
   disagree with it, is laid through those beats and extended over the track. Its tempo and position
   are then fitted to the attacks. A vote on the energy per beat chooses the
   first beat of the bar. Changing tempo: the network's own beats are kept and irregular stretches
   are repaired.

### Effect on the result

A preset replaces the beats, `bpm` and `bpm_raw`. Everything counted on them follows:

| Follows the preset | Stays with Sonara's tracker |
|---|---|
| `bpm`, `bpm_raw`, `bpm_confidence` | `bpm_candidates` |
| `beats`, `beat_times_sec`, `grid_offset_sec` | `grid_stability` |
| `downbeats`, `four_bar_starts` | |
| `tempo_curve`, `tempo_variability` | |
| time signature, chords, rhythm levels | |
| `segments`, `intro_end_sec`, `outro_start_sec` | |
| `embedding` | |

Onsets, key and the spectral values do not depend on `grid_mode`.

`bpm_confidence` follows only in part: its candidate score and onset density come from Sonara's
tracker.

The preset's own count of four gives `downbeats`, on short tracks too. The four-bar vote above then
only chooses which of those bars start a block; there are no blocks where the count of four breaks.
Where the meter is found to be triple, the bar starts come from Sonara's vote on the preset's
beats.

When a preset finds no beats, `beats` is empty and `bpm` is the value of Sonara's tracker.

### BPM range

`bpm_min` and `bpm_max` fold the preset's tempo and beats too, without the edge tolerance of the
`sonara` preset: beats are added halfway or every other one is removed. Without a range, a preset's
result is folded into 70 to 180 BPM. The exception is a changing tempo in high precision, which
keeps the octave the network found. `bpm` is a multiple of 0.01.

### License

The three high precision presets use network weights licensed CC BY-NC-SA 4.0, which do not allow
commercial use without permission from the rights holders. The weights are compiled into the
library, so the condition applies to every build, whichever preset is used. See
[THIRD-PARTY.md](../../THIRD-PARTY.md).

## Tempo curve

Each interval between consecutive beats gives one value, `60 / interval`, from sub-frame positions.
A median over five values then smooths the curve. The first two and last two values stay as they
are. `tempo_variability` is the standard deviation of the smoothed curve divided by its mean.

On a steady track the beats lie on a constant grid, so the curve shows `bpm` throughout and the
variability is about 0. Whether a track is played freely is better read from `grid_stability`.

`sonara.tempo_curve` takes whole-frame beats, so it knows only a few tempo values: at 22 050 Hz,
123.0 and 129.2 BPM are neighbours. Its `smooth` is off by default.

## Rhythm levels

These values tell how strongly the onset envelope repeats between the beats. The envelope is cut
into frames of 8 s every 0.5 s. In each frame the mean is removed and the autocorrelation, divided
by its value at lag 0, is read at three lags derived from `bpm`:

```text
T     = 60 / bpm
b     = acf(T)          the beat
d     = acf(T / 2)      eighth notes, twice the tempo
h     = acf(2 * T / 3)  one and a half times the tempo: triplets, shuffle, 3 against 2

rhythm_level_double_ratio       = mean(d) / mean(b)
rhythm_level_one_and_half_ratio = mean(h) / mean(b)
rhythm_level_confidence         = mean(b)
```

Lags between frames are interpolated linearly and negative autocorrelation counts as 0. The means
run over all 8 s frames that contain any variation.

All three values refer to `bpm`. If `bpm` is at half the felt tempo, "eighth notes" are the felt
beats. With a low confidence the ratios divide two small numbers and mean little. One tempo serves the
whole track, and an error of one or two per cent in it already changes the ratios noticeably. The
half-tempo level is not measured.

## Percussive ratio

`hpss_percussive_ratio` separates sustained from struck sound with two median filters on the
magnitude spectrogram (FitzGerald 2010, with the defaults of `librosa.decompose.hpss`). A sustained
tone is a horizontal line, so a median along time keeps it. A drum hit is a vertical line, so a
median along frequency keeps it.

```text
H = median of |X| over time         P = median of |X| over frequency
harmonic   = |X| * H^2 / (H^2 + P^2)
percussive = |X| * P^2 / (H^2 + P^2)

hpss_percussive_ratio = sum(percussive^2) / (sum(harmonic^2) + sum(percussive^2))
```

The filters span 31 frames by 31 bins at 22 050 Hz, which is 0.72 s by 334 Hz. At other analysis
rates the same time and frequency are converted to frames and bins, rounded up to an odd number: 63
by 17 at 44 100 Hz. The edges are mirrored. The Rust functions `decompose::hpss` and `effects::hpss`
treat the edges differently, so a ratio computed from their output is not the same.

The value is a ratio of energies: loud passages dominate it, and the overall level does not matter.

## Limits

- **Tempo level.** Many tracks can be counted at two tempi, and listeners disagree about it too.
  Half and double tempo are common errors, above all in drum and bass, dubstep and similar styles.
  The evidence test never compares octaves. A BPM range is the only way to say which octave you
  want, and both octaves can fit a wide range.
- **Other ratios.** Readings at 3:2 or 4:3 of the tempo occur in broken and polymetric rhythms. A
  range does not correct them.
- **Beat phase.** The beats can sit on the off-beat, half a beat away, when a strong instrument
  plays between the beats. This holds for every preset.
- **Bar start.** The assumption that sections begin on a four-bar boundary fits club music.
  Elsewhere the first beat of the bar is much less certain, and short excerpts offer few section
  changes to count. One offset serves the whole track, so an extra bar or a section of odd length
  moves the four-bar blocks off the music that follows. An added half bar does the same to the
  downbeats.
- **Changing tempo.** The `sonara` tracker uses one period for the whole track. It tolerates small
  drift, but on a track with a large change it can lose the beat, and `bpm` is then one number for
  several tempi. `dynamic`, `high_precision_dynamic` and `high_precision_auto` are built to follow
  changes, and the automatic choice can also take a steady track for a changing one.
- **Meter.** It depends on correct beats. A tracker on another level changes what repeats. Short or
  uniform material can pass the significance test by chance.
- **Percussive ratio.** Long low drums such as an 808 kick count as harmonic, and distorted guitars
  count as percussive.
- **Analysis rate.** FFT size and hop are fixed in samples, so a higher rate means shorter frames.
  Compare envelopes, rhythm levels and the percussive ratio only between results at the same rate.
- **Thresholds.** The numbers in the choice of the tempo level, the integer rules,
  `bpm_confidence`, and the 200 Hz and 5 kHz borders of the bar vote are choices of this project,
  not values from the literature.

## Sources

| Topic | Source |
|---|---|
| Beat tracking by dynamic programming | D. Ellis, "Beat Tracking by Dynamic Programming", 2007 |
| `ln(1 + power)` flux | S. Böck, F. Krebs, M. Schedl, "Evaluating the Online Capabilities of Onset Detection Methods", ISMIR 2012; madmom's `LogarithmicSpectrogram` |
| Bar start from section changes | M. Zehren, M. Alunno, P. Bientinesi, "Automatic Detection of Cue Points for DJ Mixing", 2020, arXiv:2007.08411, and its code, Automix |
| Checkerboard novelty | J. Foote, 2000 |
| Meter | F. Gouyon, P. Herrera, "Determination of the meter of musical audio signals: Seeking recurrences in beat segment descriptors", AES 114th Convention, 2003 |
| Significance of the meter | M. Bartlett, 1946 (variance of an autocorrelation) |
| Presets | recordbox by Adam Sardo, see [THIRD-PARTY.md](../../THIRD-PARTY.md) |
| Downbeat network | S. Böck, F. Krebs, G. Widmer, "Joint Beat and Downbeat Tracking with Recurrent Neural Networks", ISMIR 2016 |
| Rhythm levels: frames and lags | G. Peeters, "Spectral and Temporal Periodicity Representations of Rhythm for the Automatic Classification of Music Audio Signal", IEEE TASLP 19(5), 2011; factors as in `librosa.feature.tempogram_ratio` |
| Rhythm levels: mean removal | G. Tzanetakis, P. Cook, "Musical Genre Classification of Audio Signals", IEEE TSAP 10(5), 2002 |
| Rhythm levels: negative values set to 0 | T. Tolonen, M. Karjalainen, "A Computationally Efficient Multipitch Analysis Model", IEEE TSAP 8(6), 2000 |
| Median-filter separation | D. FitzGerald, "Harmonic/Percussive Separation Using Median Filtering", DAFx 2010; defaults of `librosa.decompose.hpss` |
| Filter size in seconds and hertz | J. Driedger, M. Müller, S. Disch, "Extending Harmonic-Percussive Separation of Audio Signals", ISMIR 2014; conversion as in `libfmp` |
