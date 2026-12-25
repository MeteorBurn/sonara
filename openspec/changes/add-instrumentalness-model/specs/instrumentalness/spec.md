# Spec Delta

## Purpose

Tells a user of the library how confident Sonara is that a track contains a live or acoustic
instrument, judged from the track's audio alone.

## ADDED Requirements

### Requirement: Instrumentalness confidence
The library SHALL return `instrumentalness`, a number from 0 to 1, as its confidence that the track
contains a live or acoustic instrument part or a short isolated cut of one. A higher number SHALL mean
higher confidence, not a larger share of the track.

#### Scenario: Track with a played instrument
- **WHEN** a track with a clearly audible live or acoustic instrument part is analyzed with the feature requested
- **THEN** the result contains `instrumentalness` as a finite number from 0 to 1

#### Scenario: Instrument in only one section
- **WHEN** the instrument plays in only one section of a long track
- **THEN** the value expresses confidence that the instrument is present and is not defined as the share of time it plays

### Requirement: Self-contained analysis
The library SHALL compute the value from the track's audio alone, without embeddings from other models,
other programs, downloads or network access.

#### Scenario: Offline computer
- **WHEN** a track is analyzed on a computer that has only Sonara installed and no network connection
- **THEN** `instrumentalness` is computed

### Requirement: Opt-in feature
The library SHALL compute the value in `full` mode or when `instrumentalness` is requested by name,
and SHALL leave its keys out of the result otherwise.

#### Scenario: Full mode
- **WHEN** a track is analyzed in `full` mode
- **THEN** the result contains the `instrumentalness` key

#### Scenario: Requested by name
- **WHEN** a track is analyzed with `features=["instrumentalness"]`
- **THEN** the result contains the `instrumentalness` key and no features that were not requested

#### Scenario: Lighter modes
- **WHEN** a track is analyzed in `compact` or `playlist` mode without naming the feature
- **THEN** the result has no `instrumentalness` keys

### Requirement: Undecidable input
The library SHALL return `None` for a requested value when the audio gives nothing to judge, and SHALL
NOT return a neutral number in its place.

#### Scenario: Silent track
- **WHEN** the feature is requested for a track of digital silence
- **THEN** `instrumentalness` is `None`

#### Scenario: Track shorter than the network's input
- **WHEN** the feature is requested for a track shorter than one input window of the network
- **THEN** `instrumentalness` is `None`

#### Scenario: Sample rate too low
- **WHEN** the analysis sample rate does not carry the frequency range the network reads
- **THEN** `instrumentalness` is `None`

### Requirement: Identifiable model
The result SHALL carry `instrumentalness_version`, an integer that identifies the network, whenever
the feature was requested. The integer SHALL change when a new network can return different values for
the same audio.

#### Scenario: Stored value from an older network
- **WHEN** an application reads a stored result whose version differs from the one the installed library reports
- **THEN** it can tell that the value must be computed again without comparing the audio

### Requirement: Repeatable value
The library SHALL return the same value for the same audio, settings and build, whether the track is
analyzed alone or in a batch.

#### Scenario: Single and batch analysis
- **WHEN** the same file is analyzed once alone and once as part of a batch with the same settings
- **THEN** both results contain the same `instrumentalness` value
