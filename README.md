# Sonara

Sonara is a music analysis library written in Rust, with Python bindings. It decodes an audio file and
returns the track's tempo, beats, key, chords, loudness, spectrum, sections and other descriptors as
one record. It also compares tracks by sound and recognizes copies of the same recording.

Every value is computed from the signal with fixed formulas. There is no training step, no
bundled neural network, and nothing to download.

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
root; after a change in Rust, rebuild with `python scripts/build_bindings.py` (which runs
`maturin develop --release --locked` only when Rust sources changed):

```bash
python -m pip install "maturin>=1.9,<2" "numpy>=1.23,<3"
python scripts/build_bindings.py
```

The core crate needs neither Python nor maturin: `cargo check -p sonara`.

### Rust crate features and WAV decoder

- `default = ["native-wav"]`: enables Sonara's built-in 240 KiB block RIFF/WAV reader for 8/16/24/32-bit PCM,
  24-in-32 `WAVE_FORMAT_EXTENSIBLE`, and 32/64-bit IEEE float WAVs (with automatic Symphonia 0.6.1 fallback
  for compressed WAVs).
- `--no-default-features`: disables the native WAV reader and routes all WAV files through Symphonia 0.6.1.
- `SONARA_WAV_DECODER=symphonia`: runtime environment override that routes WAV decoding through Symphonia
  without rebuilding.
- `accelerate`: optional BLAS acceleration on macOS.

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

## Benchmarks

Measured on Intel Core i9-10900K (10C/20T @ 3.70 GHz), Windows x64, Rust release (`opt-level = 3`,
`lto = "fat"`, `codegen-units = 1`), Python 3.12, `sr=22050`.

### Track analysis

Measured on 15 real tracks (79.38 min total: 7 FLAC, 5 WAV, 2 AIFF, 1 M4A, including 44.1/48/96 kHz
material), `sr=22050`:

| Mode | Sequential (`analyze_file`) | Parallel (`analyze_batch`) | Batch speedup |
| --- | ---: | ---: | ---: |
| `compact` | 5.11 s (340 ms/track, ~930× RT) | 1.21 s (80 ms/track, ~3,950× RT) | 4.24× |
| `playlist` | 6.18 s (412 ms/track, ~770× RT) | 1.86 s (124 ms/track, ~2,550× RT) | 3.32× |
| `full` | 11.88 s (792 ms/track, ~400× RT) | 5.74 s (383 ms/track, ~830× RT) | 2.07× |

Across 10 × 3-minute 44.1 kHz stereo 16-bit WAV tracks (30.0 min, 303 MiB): `compact` runs at
**113 ms/track** sequential / **25.9 ms/track** batch (**~6,940× RT**), `playlist` at **159 / 59.9 ms/track**
(**~3,000× RT**), and `full` at **361 / 196 ms/track** (**~918× RT**). In-memory `analyze_signal` on a
3-minute stereo 44.1 kHz signal (`target_sr=22050`): `compact` **88.1 ms**, `playlist` **138.6 ms**, `full`
**334.4 ms**.

### Audio decoding

- **Native WAV reader (`native-wav`):** `load(..., sr=0)` decodes 303 MiB of 16-bit stereo WAV in
  **329.4 ms** (**920 MiB/s**), vs **378.2 ms** via `SONARA_WAV_DECODER=symphonia` (1.15× faster). On a
  mixed 412 MiB real-track WAV set (16/24-bit PCM and 32-bit float), native block decoding runs in
  **282.6 ms** vs **409.4 ms** with Symphonia (1.45×) and **1,330.6 ms** with the former Hound reader
  (4.71×).
- **Parallel FLAC decoding:** Single-file FLAC decoding decodes packet batches across threads, cutting 7
  real FLAC tracks from **2,859 ms** to **1,108 ms** (**2.58× faster**, bit-identical). `analyze_batch`
  parallelizes across files instead to avoid thread oversubscription.

### Toolbox functions

Python API vs `librosa` (`bench/vs-librosa/benchmark_vs_librosa.py`, 22.05 kHz mono, median of 20 runs):

| Function | Input | `librosa` | `sonara` | Speedup |
| --- | --- | ---: | ---: | ---: |
| `melspectrogram` | 5 s, 128 mels | 5.72 ms | 0.53 ms | 10.8× |
| `mel` filterbank | 128 mels | 1.70 ms | 0.21 ms | 8.2× |
| `mfcc` | 5 s, 20 coeffs | 5.56 ms | 0.69 ms | 8.1× |
| `istft` | 1 s, `n_fft=2048` | 1.75 ms | 0.23 ms | 7.7× |
| `chroma_stft` | 1 s | 2.88 ms | 0.43 ms | 6.8× |
| `spectral_centroid` | 1 s | 1.16 ms | 0.24 ms | 4.8× |
| `stft` | 1 s / 5 s (`n_fft=2048`) | 0.76 / 2.83 ms | 0.18 / 1.01 ms | 4.1× / 2.8× |
| Cold start (`import` + `stft` + `mel` + `mfcc`) | 1 s | 1,562 ms | 121 ms | 12.9× |

Longer signals (22.05 kHz mono, median of 5 runs): `melspectrogram` (30 s) **1.66 ms**, `mfcc` (30 s)
**2.26 ms**, `onset_strength` (30 s) **2.71 ms**, `istft` (30 s) **2.98 ms**, `dissonance` (30 s)
**3.08 ms**, `hpcp` (30 s) **3.14 ms**, `chroma_stft` (30 s) **3.83 ms**, `cqt` (10 s, 84 bins) **4.34 ms**,
`beat_track` (30 s) **4.36 ms**, `yin` (30 s) **6.54 ms**, `stft` (30 s) **7.64 ms**, `pyin` (10 s)
**81.0 ms**, `melody_separate` (10 s) **89.3 ms**.

All track analysis entry points (`analyze_file`, `analyze_signal`, `analyze_batch`, `augment_analysis`) and
34 heavy toolbox functions release the Python GIL while executing in Rust.

## Before you rely on a value

- **Tempo** can be read at half or double speed. If you know the octave you want, pass `bpm_min` and
  `bpm_max`.
- **A value that is undecidable or undefined** is either missing, `None` or a documented stand-in value. A
  silent track, for example, reads 120 BPM.
- **Stored records** carry the version of the analysis that made them. Compare it before you mix old and
  new results.
- **Descriptors measure sound, not opinion.** Subjective scores without a verified definition
  (genre, mood, danceability) are left out.

## Documentation

| Page | Read it to |
|---|---|
| [Changelog](CHANGELOG.md) | see what changed in each release |
| [Third-party licenses](THIRD-PARTY.md) | inspect ported third-party code and licenses |

## License

[MIT](LICENSE). [THIRD-PARTY.md](THIRD-PARTY.md) lists all ported third-party code and vendored
dependencies.
