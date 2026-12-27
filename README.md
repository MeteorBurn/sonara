# Sonara

Sonara is a music analysis library written in Rust, with Python bindings. It decodes an audio file and
returns the track's tempo, beats, key, chords, loudness, spectrum, sections and other descriptors as
one record. It also compares tracks by sound and recognizes copies of the same recording.

Every value is computed from the signal with fixed formulas. There is no training step and nothing to
download. The one neural network in the library, madmom's downbeat network, runs only with the
`high_precision` values of `grid_mode`, the setting that selects the beat-tracking algorithm.

This repository is an independent fork of [kkollsga/sonara](https://github.com/kkollsga/sonara) with
its own API and results. The `sonara` packages on PyPI and crates.io are not built from it.

## Install

You need Python 3.10 or later, a stable Rust toolchain and Git. Activate the virtual environment that
should receive the package, then build it from source:

```bash
git clone https://github.com/MeteorBurn/sonara
cd sonara
pip install .
```

Wheels of published versions are on the
[releases page](https://github.com/MeteorBurn/sonara/releases). A wheel can be older than this
documentation.

To work on the code, build the bindings into a virtual environment named `.venv` in the repository
root; after a change in Rust, build again:

```bash
python -m pip install "maturin>=1.9,<2" "numpy>=1.23,<3"
maturin develop --release --locked
```

The core crate needs neither Python nor maturin: `cargo check -p sonara`.

## Quick start

```python
import sonara

track = sonara.analyze_file("track.wav", mode="playlist")
print(track["bpm"], track["key"], track["loudness_lufs"])
track.print()  # a readable summary
```

Sonara reads WAV, AIFF, CAF, FLAC, MP3, AAC, ALAC and Ogg Vorbis. It does not read Opus, WMA or WavPack.

The result is a dictionary. `mode` decides how much goes into it:

| Mode | Content |
|---|---|
| `compact` (default) | tempo, beats, onsets, level, brightness, loudness |
| `playlist` | the above, plus the spectrum, timbre, chroma, key and chords |
| `full` | everything, including bars, sections, stereo field, the embedding and the fingerprint |

Or name exactly what you need:

```python
track = sonara.analyze_file("track.wav", features=["key", "beatgrid", "structure"])
for segment in track["segments"]:
    print(segment["name"], segment["start_sec"], segment["end_sec"])
```

Analyze many files in parallel. A damaged file becomes a failed entry and does not stop the rest:

```python
for track in sonara.analyze_batch(["track.wav", "missing.flac"]):
    if track.failed:
        print(track["path"], track["error_kind"])
    else:
        print(track["path"], track["bpm"])
```

Compare two tracks:

```python
a = sonara.analyze_file("a.wav", features=["embedding", "fingerprint"])
b = sonara.analyze_file("b.wav", features=["embedding", "fingerprint"])
print(sonara.similarity(a, b))         # 0 to 1: how alike they sound
print(sonara.fingerprint_match(a, b))  # near 1 for copies of one recording
```

## Before you rely on a value

- **Tempo** can be read at half or double speed. If you know the octave you want, pass `bpm_min` and
  `bpm_max`.
- **A value that is undecidable or undefined** is either missing, `None` or a documented stand-in value. A
  silent track, for example, reads 120 BPM.
- **Stored records** carry the version of the analysis that made them. Compare it before you mix old and
  new results.
- **Descriptors measure sound, not opinion.** There is no genre, mood or danceability.
  Scores without a published formula are left out.

## Documentation

| Page | Read it to |
|---|---|
| [Changelog](CHANGELOG.md) | see what changed |

## License

`MIT AND CC-BY-NC-SA-4.0`. The code is under the [MIT license](LICENSE). The weights of madmom's
downbeat network are under [CC BY-NC-SA 4.0](sonara/models/madmom/LICENSE) and are compiled into every
build. **A build of Sonara therefore may not be used commercially** without permission from the holders
of the rights to those weights. [THIRD-PARTY.md](THIRD-PARTY.md) lists all ported code and data.
