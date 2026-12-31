# Sonara

A music analysis library in Rust with its own course of development, in the same category as librosa and
Essentia. It measures tracks and compares them; choosing and ordering tracks is left to the program built on it.

## Language

### Two layers

**Track analysis**:
The measurement of one whole track in a single run, from audio to record.
_Avoid_: scan, processing

**Toolbox function**:
A public function that is used on its own, outside track analysis.
_Avoid_: helper, legacy function

### Asking for an analysis

**Feature**:
A named part of track analysis that a caller can request; it brings one or more fields of the record.
_Avoid_: descriptor (for the name in a request), field

**Core feature**:
A feature measured in every track analysis, whatever was requested.
_Avoid_: required feature, default feature

**Opt-in feature**:
A feature left out of the compact and playlist modes; only the full mode or an explicit request brings it.
_Avoid_: full-only feature, extended feature

**Mode**:
A ready-made choice of features. An explicit list of features replaces it.
_Avoid_: preset, level

**Analysis rate**:
The sample rate at which the mono mix of a track is analyzed; it can differ from the file's own rate.
_Avoid_: sample rate (without saying which)

**Mono mix**:
The average of all channels of a track, on which most of track analysis runs.
_Avoid_: mono signal, downmix

**Original channels**:
The channels of the input at its own sample rate, before the mono mix; loudness, dynamics and stereo width are measured on them.
_Avoid_: native signal, raw audio

**Frame**:
One step of track analysis in time; beats and onsets are given as frame numbers.
_Avoid_: window, block

**Sounding frame**:
A frame loud enough, next to the loudest frame of the same track, to count when a descriptor is averaged over the track.
_Avoid_: active frame, voiced frame, non-silent frame

### What analysis gives

**Record**:
The result of one track analysis: the track's descriptors and the settings they were measured with.
_Avoid_: card, report

**Stored record**:
A record that was kept after its track analysis and is read back later.
_Avoid_: cached record, old record

**Descriptor**:
One measured property of a track's sound, such as tempo, key or loudness.
_Avoid_: metric, tag

**Field**:
One named value of a record, such as `bpm` or `beats`. One descriptor can take several fields.
_Avoid_: key (a musical term here), column

**Derived formula**:
A descriptor's formula obtained by studying a trained model instead of taken from a publication.
_Avoid_: distilled model, learned descriptor

**Provenance**:
The part of a record that says how it was made: the settings and the version of the analysis.
_Avoid_: metadata, tags

**Schema**:
What the fields of a record mean and how they are measured, under one number. Records of different schemas are not comparable.
_Avoid_: format, layout, record version

**Augment**:
To add missing features to a stored record without repeating the whole analysis, measured with the settings of that record.
_Avoid_: update, migrate

**Evidence**:
The fields of a record from which a feature can be calculated without the audio.
_Avoid_: dependency, input fields

**Confidence**:
How far a measured value can be trusted. It is not the probability that the value is right.
_Avoid_: probability, accuracy

**Absent value**:
A field with no value because its feature was not requested or the property is undefined on the track.
_Avoid_: abstention, undecidable value

**Missing field**:
A field of a core feature that a stored record lacks. Every track analysis writes it, so the record is damaged, and nothing is calculated in its place.
_Avoid_: absent value, empty field

**Abstention**:
A measurement that ran but could not decide: the record says so instead of giving a value, and the confidence is kept.
_Avoid_: failure, error

**Stand-in value**:
An ordinary-looking value stored where the property is undefined on the track, such as 120 BPM for silence.
_Avoid_: fallback (for a value), placeholder, default

### Rhythm and form

**Pulse**:
A regular repetition in the music, at whatever level it is strongest: the beat, half of it or a multiple.
_Avoid_: beat (when the level is not chosen), tempo

**Onset envelope**:
A frame-by-frame series that rises where sound enters.
_Avoid_: onset curve, novelty curve

**Tempo level**:
Which of the pulses in the music is counted as the beat, as with 87 or 174 BPM for the same track.
_Avoid_: metrical level, octave

**Tempo candidate**:
One of the strongest tempos found in a track before one is chosen.
_Avoid_: alternative BPM

**Tempo range**:
The limits into which the reported tempo is doubled or halved after it is measured.
_Avoid_: fold range, BPM range

**Beat grid**:
The positions of a track's beats and of the bars they form.
_Avoid_: beat map

**Four-bar block**:
Four bars that belong together in the music, starting on a downbeat.
_Avoid_: phrase

**Bar level**:
The average level of one part of the sound, such as the low band, over one bar.
_Avoid_: bar energy

**Percussive sound**:
The short, sharp part of the sound, whatever instrument makes it.
_Avoid_: drums, kick

**Segment**:
One large section of a club track, with a start, an end and a name: intro, drop, breakdown or outro. A segment without a name is undecided.
_Avoid_: boundary (for a raw frame cut), part (on its own), phrase

**Intro**:
The start of a track, until the full beat or all instruments enter or the first breakdown begins.
_Avoid_: opening, lead-in

**Drop**:
A section with the low end and the percussive sound both in full force, whether or not a breakdown comes before it.
_Avoid_: main part, chorus

**Breakdown**:
A section in which the low end and the percussive sound have both clearly fallen.
_Avoid_: break, bridge

**Outro**:
The end of a track, after the last full beat or from where only the bare beat is left.
_Avoid_: ending, tail

**Strength**:
How large one change of sound in a track is, relative to the largest change in the same track.
_Avoid_: confidence, novelty

**Main part**:
The stretch of a track between its intro and its outro, with every drop and breakdown in it.
_Avoid_: body, drop (one section of it)

### Comparing tracks

**Similarity**:
How alike two different tracks sound, from 0 to 1.
_Avoid_: match, affinity (for a frame pair)

**Fingerprint**:
A compact trace of a recording that identifies copies of that same recording.
_Avoid_: embedding, hash

**Embedding**:
A fixed-length list of numbers calculated from a record, by which similarity compares tracks. It is designed by hand, not learned.
_Avoid_: similarity vector, fingerprint

**Similarity profile**:
A choice of how much each part of the embedding counts in a comparison.
_Avoid_: mode, preset

### Harmony and tonal space

**Chroma**:
Energy folded across octaves into pitch classes, usually twelve starting at a base pitch class.
_Avoid_: pitch, notes, pitch class (for the whole vector)

**CENS**:
Chroma energy normalized, quantized into coarse levels, and smoothed over time for robustness to tempo and timbre changes.
_Avoid_: smoothed chroma, normalized chroma

**Tonnetz**:
A six-dimensional coordinate representation of harmonic content on three tonal circles: fifths, minor thirds, and major thirds.
_Avoid_: tonal centroid (on its own), chord vector

### Structure and sequence

**Novelty curve**:
A frame-by-frame series measuring how sharply local musical content or self-similarity changes around each frame.
_Avoid_: strength, onset envelope

**Segment boundary**:
A frame index marking the left start of a contiguous, unlabeled region in a feature sequence, as returned by clustering.
_Avoid_: segment (for the index itself), section

**Recurrence matrix**:
A square frame-by-frame matrix showing which frames within one sequence resemble each other, as links, distances, or affinities.
_Avoid_: track similarity, self-correlation

**Cross-similarity**:
A frame-by-frame matrix comparing each frame of one sequence against the frames of a reference sequence.
_Avoid_: similarity (without "cross"), distance matrix (when linked or affinity-weighted)

**Affinity**:
A frame-pair likeness score in `[0, 1]` derived from distance, where linked identical frames score 1.
_Avoid_: similarity (for a frame pair), connectivity

**Time-lag matrix**:
A recurrence matrix sheared so rows index the time lag between frames rather than absolute time, turning repeated diagonals into horizontal lines.
_Avoid_: lag spectrogram, autocorrelation matrix

**Warping path**:
An ordered sequence of `(row, col)` frame pairs aligning two sequences from start to end.
_Avoid_: alignment curve, step map

**Subsequence alignment**:
Aligning a query anywhere inside a longer target without pinning the path to the target's start or end.
_Avoid_: partial DTW, banded DTW

### Pitch representations and decomposition

**Log-frequency spectrogram**:
A time-frequency representation formed by projecting a short-time spectrum onto geometrically spaced frequency bands, such as semitones or quarter-tones.
_Avoid_: log spectrogram (confused with decibel scaling), CQT spectrogram

**Pitch spectrogram**:
A time-frequency representation whose rows correspond to discrete musical pitches under a chosen interval system and tuning, rather than linear frequency bins.
_Avoid_: note spectrogram, chroma spectrogram

**Interval system**:
The rule that defines the pitch ratios within one octave, such as equal temperament, Pythagorean tuning, or p-limit just intonation.
_Avoid_: scale (ambiguous with musical mode or amplitude scaling), temperament (excludes just intonation), tuning (on its own)

**Tuning offset**:
How far the pitch of a track, or of a grid laid over it, lies from A4 = 440 Hz. A record gives it in cents; a toolbox function takes it in fractions of one grid step.
_Avoid_: tuning (without saying which unit), interval system

**Pitch template**:
A spectral profile for one musical pitch, modeling its fundamental and harmonic overtones across frequency bins.
_Avoid_: pitch filter (a filterbank row, not a decomposition atom), harmonic comb

**Residual template**:
A broadband, non-pitched spectral profile paired with pitch templates in NMF to absorb transients and noise that harmonics cannot explain.
_Avoid_: noise basis, onset template

**Activation**:
The frame-by-frame weight of a spectral template over time in a non-negative matrix factorization.
_Avoid_: gain, envelope, component (the template itself, not its time curve)

**Multi-rate filterbank**:
A bank of time-domain bandpass filters divided across lower working sample rates by pitch range so narrow low-frequency bands remain accurate.
_Avoid_: octave filterbank, STFT pitch bank

**Band energy**:
The squared filtered signal summed over a frame window in a multi-rate filterbank and scaled to the input rate, rather than averaged per sample.
_Avoid_: mean-square power, band RMS

**Nearest-neighbor filter**:
A spectrogram filter that replaces each frame by aggregating the similar frames selected by a recurrence matrix, including the frame itself only when the matrix links it.
_Avoid_: REPET-SIM (the full separation method with minimum masking), temporal smoothing

**Repeating background**:
The recurring spectral pattern estimated for each pooled time slice from the median of its nearest non-adjacent neighbors in the same track.
_Avoid_: accompaniment (in the stem-separation sense), rhythm section, backing track

**Foreground share**:
The share of spectral energy above 200 Hz that does not repeat across a track's other moments — such as vocals, solos, and non-repeating leads — separated from the repeating background by REPET-SIM with Wiener soft masking.
_Avoid_: vocalness, voice share, melody ratio, percussive share
