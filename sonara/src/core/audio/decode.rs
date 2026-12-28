//! Reading an audio file: the WAV fast path, Symphonia for everything else, the downmix,
//! the file's duration and sample rate.

use std::path::Path;

use ndarray::{Array1, ArrayView1};

use super::resample::resample;
use super::tags::{merge_format_metadata, TrackTags};
use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Decoded audio stored as one contiguous `Vec<Float>` per channel.
///
/// Both the native WAV block reader and Symphonia decode directly into this
/// layout so original-channel measures (`ebur128`, `native_dynamics`,
/// `stereo_field`, `to_mono`) read stride-1 slices without flattening copies.
#[derive(Debug, PartialEq)]
pub(crate) struct DecodedChannels {
    channels: Vec<Vec<Float>>,
}

impl DecodedChannels {
    pub(crate) fn from_planes(channels: Vec<Vec<Float>>) -> Self {
        Self { channels }
    }

    pub(crate) fn n_channels(&self) -> usize {
        self.channels.len()
    }

    pub(crate) fn n_frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    pub(crate) fn as_views(&self) -> Vec<ArrayView1<'_, Float>> {
        self.channels
            .iter()
            .map(|ch| ArrayView1::from(ch.as_slice()))
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn plane(&self, channel: usize) -> &[Float] {
        &self.channels[channel]
    }

    /// Mix all channels to mono in place inside channel 0, dropping secondary
    /// channel buffers immediately with no reallocation (`D-AUDIO-11`).
    ///
    /// Each frame sums in channel order starting from `0.0` and divides once by
    /// `n_channels as Float`, matching [`super::resample::to_mono`] bit-for-bit (`I-AUDIO-01`).
    pub(crate) fn into_mono(mut self) -> Array1<Float> {
        match self.channels.len() {
            0 => Array1::from_vec(Vec::new()),
            1 => Array1::from_vec(self.channels.pop().expect("len == 1")),
            2 => {
                let mut iter = self.channels.into_iter();
                let mut ch0 = iter.next().expect("len == 2");
                let ch1 = iter.next().expect("len == 2");
                for (a, &b) in ch0.iter_mut().zip(&ch1) {
                    *a = ((0.0 as Float + *a) + b) / 2.0 as Float;
                }
                Array1::from_vec(ch0)
            }
            n_ch => {
                let mut iter = self.channels.into_iter();
                let mut out = iter.next().expect("n_ch >= 3");
                for a in &mut out {
                    *a += 0.0 as Float;
                }
                for ch in iter {
                    for (a, &b) in out.iter_mut().zip(&ch) {
                        *a += b;
                    }
                }
                let denom = n_ch as Float;
                for a in &mut out {
                    *a /= denom;
                }
                Array1::from_vec(out)
            }
        }
    }

    /// Extract `[start..end)` frames and mix to mono in exact channel order.
    pub(crate) fn slice_and_into_mono(mut self, start: usize, end: usize) -> Array1<Float> {
        let total = self.n_frames();
        if start == 0 && end == total {
            return self.into_mono();
        }
        match self.channels.len() {
            0 => Array1::from_vec(Vec::new()),
            1 => {
                let mut ch0 = self.channels.pop().expect("len == 1");
                ch0.truncate(end);
                ch0.drain(..start);
                ch0.shrink_to_fit();
                Array1::from_vec(ch0)
            }
            n_ch => {
                let len = end.saturating_sub(start);
                let mut out = vec![0.0 as Float; len];
                for ch in &self.channels {
                    for (a, &b) in out.iter_mut().zip(&ch[start..end]) {
                        *a += b;
                    }
                }
                let denom = n_ch as Float;
                for a in &mut out {
                    *a /= denom;
                }
                Array1::from_vec(out)
            }
        }
    }
}

// ============================================================
// Audio I/O
// ============================================================

/// Load an audio file as a floating-point time series.
///
/// Audio is automatically resampled to the given rate (default 22050 Hz).
/// Use `sr=None` (pass 0) to preserve the native sample rate.
///
/// - `path`: Path to audio file (WAV, FLAC, OGG, MP3, etc.)
/// - `sr`: Target sample rate. 0 means use native.
/// - `mono`: Convert to mono if true. False is an error for a file with more
///   than one channel: multi-channel output is not supported.
/// - `offset`: Start reading after this many seconds.
/// - `duration`: Only read this many seconds, at most to the end of the file (0 = all).
pub fn load(
    path: &Path,
    sr: u32,
    mono: bool,
    offset: Float,
    duration: Float,
) -> Result<(Array1<Float>, u32)> {
    let (y, sr, _tags) = load_with_tags(path, sr, mono, offset, duration, false)?;
    Ok((y, sr))
}

/// Like [`load`], but optionally also extracts container/stream metadata tags.
///
/// When `want_tags` is `false` this does exactly the same work as [`load`] and
/// returns `None` for the tags — the default fast path pays nothing. When
/// `true`, tags are read from symphonia-decoded containers (see [`TrackTags`]);
/// WAV files use the native WAV reader when the `native-wav` feature is enabled
/// (unless `SONARA_WAV_DECODER=symphonia`), retry through Symphonia 0.6 on
/// failure, and always yield `None`.
pub fn load_with_tags(
    path: &Path,
    sr: u32,
    mono: bool,
    offset: Float,
    duration: Float,
    want_tags: bool,
) -> Result<(Array1<Float>, u32, Option<TrackTags>)> {
    for (param, seconds) in [("offset", offset), ("duration", duration)] {
        if seconds.is_nan() || seconds < 0.0 {
            return Err(SonaraError::InvalidParameter {
                param,
                reason: format!("must be 0 or more seconds, got {seconds}"),
            });
        }
    }
    let (decoded, native_sr, tags) = decode_planar(path, want_tags)?;
    let n_channels = decoded.n_channels();
    // Multi-channel output is not implemented: refuse it rather than return
    // one channel as if it were the whole file.
    if n_channels > 1 && !mono {
        return Err(SonaraError::InvalidParameter {
            param: "mono",
            reason: format!(
                "the file has {n_channels} channels and multi-channel output is not supported; \
                 use mono=true"
            ),
        });
    }

    // Apply offset and duration
    let offset_samples = (offset * native_sr as Float) as usize;
    let total_samples = decoded.n_frames();

    let end_sample = if duration > 0.0 {
        let dur_samples = (duration * native_sr as Float) as usize;
        offset_samples.saturating_add(dur_samples).min(total_samples)
    } else {
        total_samples
    };

    if offset_samples >= total_samples {
        return Err(SonaraError::InvalidParameter {
            param: "offset",
            reason: format!(
                "offset {offset}s exceeds file duration {}s",
                total_samples as Float / native_sr as Float
            ),
        });
    }

    let mut audio = decoded.slice_and_into_mono(offset_samples, end_sample);

    // Resample if needed
    let target_sr = if sr == 0 { native_sr } else { sr };
    if target_sr != native_sr {
        audio = resample(audio.view(), native_sr, target_sr)?;
    }

    Ok((audio, target_sr, tags))
}

/// Decode a file directly into planar channels at its native rate:
/// (planar channels, sample rate, tags).
pub(crate) fn decode_planar(
    path: &Path,
    want_tags: bool,
) -> Result<(DecodedChannels, u32, Option<TrackTags>)> {
    // WAV carries no tags on either backend (I-AUDIO-15).
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("wav") {
        #[cfg(feature = "native-wav")]
        if use_native_wav_decoder() {
            return match load_wav(path) {
                Ok((ch, sr)) => Ok((ch, sr, None)),
                Err(wav_err) => match load_symphonia(path, false) {
                    Ok((ch, sr, _)) => Ok((ch, sr, None)),
                    Err(symphonia_err) => Err(combine_wav_errors(path, wav_err, symphonia_err)),
                },
            };
        }
        return load_symphonia(path, false).map(|(ch, sr, _)| (ch, sr, None));
    }
    load_symphonia(path, want_tags)
}

#[cfg(feature = "native-wav")]
fn parse_wav_decoder_choice(value: Option<&std::ffi::OsStr>) -> bool {
    !value.is_some_and(|v| v.eq_ignore_ascii_case("symphonia"))
}

/// Returns `true` when `.wav` files should try the built-in native RIFF/WAV
/// block reader first. Setting `SONARA_WAV_DECODER=symphonia` (case-insensitive)
/// forces `.wav` decoding through Symphonia 0.6 at runtime.
#[cfg(feature = "native-wav")]
fn use_native_wav_decoder() -> bool {
    parse_wav_decoder_choice(std::env::var_os("SONARA_WAV_DECODER").as_deref())
}

/// 240 KiB block read buffer — divisible by 1, 2, 3, 4, 6, 8, 12, 16 bytes/sample
/// and sized to stay warm in L2 cache during PCM-to-f32 conversion.
#[cfg(feature = "native-wav")]
const WAV_CHUNK_BYTES: usize = 245_760;

/// Subformat GUID for integer PCM inside `WAVE_FORMAT_EXTENSIBLE`.
#[cfg(feature = "native-wav")]
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

/// Subformat GUID for IEEE float inside `WAVE_FORMAT_EXTENSIBLE`.
#[cfg(feature = "native-wav")]
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

#[cfg(feature = "native-wav")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WavSampleFormat {
    Int,
    Float,
}

#[cfg(feature = "native-wav")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WavHeader {
    sample_format: WavSampleFormat,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bytes_per_sample: u16,
    bits_per_sample: u16,
    data_len: u32,
    data_offset: u64,
}

#[cfg(feature = "native-wav")]
fn map_wav_read_err(path: &Path, err: std::io::Error, eof_msg: &str) -> SonaraError {
    if err.kind() == std::io::ErrorKind::UnexpectedEof {
        SonaraError::Decode(format!("{}: {eof_msg}", path.display()))
    } else {
        SonaraError::AudioFile(format!("{}: {err}", path.display()))
    }
}

#[cfg(feature = "native-wav")]
fn read_exact_wav<R: std::io::Read>(
    reader: &mut R,
    buf: &mut [u8],
    path: &Path,
    eof_msg: &str,
) -> Result<()> {
    reader
        .read_exact(buf)
        .map_err(|e| map_wav_read_err(path, e, eof_msg))
}

#[cfg(feature = "native-wav")]
fn skip_exact_wav<R: std::io::Read>(
    reader: &mut R,
    n: u64,
    path: &Path,
    eof_msg: &str,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let copied = std::io::copy(&mut std::io::Read::take(reader, n), &mut std::io::sink())
        .map_err(|e| map_wav_read_err(path, e, eof_msg))?;
    if copied < n {
        return Err(SonaraError::Decode(format!("{}: {eof_msg}", path.display())));
    }
    Ok(())
}

#[cfg(feature = "native-wav")]
fn is_supported_wav_sample_layout(
    sample_format: WavSampleFormat,
    bytes_per_sample: u16,
    bits_per_sample: u16,
) -> bool {
    matches!(
        (sample_format, bytes_per_sample, bits_per_sample),
        (WavSampleFormat::Int, 1, 8)
            | (WavSampleFormat::Int, 2, 16)
            | (WavSampleFormat::Int, 3, 24)
            | (WavSampleFormat::Int, 4, 24)
            | (WavSampleFormat::Int, 4, 32)
            | (WavSampleFormat::Float, 4, 32)
            | (WavSampleFormat::Float, 8, 64)
    )
}

/// Parse a RIFF/WAVE header, leaving `reader` positioned at byte 0 of the
/// `data` payload.
#[cfg(feature = "native-wav")]
fn parse_wav_header<R: std::io::Read>(reader: &mut R, path: &Path) -> Result<WavHeader> {
    let mut riff = [0u8; 12];
    read_exact_wav(reader, &mut riff, path, "truncated RIFF/WAVE header")?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return Err(SonaraError::Decode(format!(
            "{}: missing RIFF/WAVE header",
            path.display()
        )));
    }

    let mut pos: u64 = 12;
    let mut fmt_header: Option<(WavSampleFormat, u16, u32, u16, u16, u16)> = None;

    loop {
        let mut chunk_hdr = [0u8; 8];
        read_exact_wav(reader, &mut chunk_hdr, path, "missing WAV data chunk")?;
        let chunk_id = &chunk_hdr[0..4];
        let chunk_len = u32::from_le_bytes([
            chunk_hdr[4],
            chunk_hdr[5],
            chunk_hdr[6],
            chunk_hdr[7],
        ]);
        pos = pos
            .checked_add(8)
            .ok_or_else(|| SonaraError::Decode(format!("{}: WAV chunk offset overflow", path.display())))?;
        let padded_len = u64::from(chunk_len) + u64::from(chunk_len & 1);

        match chunk_id {
            b"fmt " => {
                if chunk_len < 16 {
                    return Err(SonaraError::Decode(format!(
                        "{}: invalid WAV fmt chunk size ({chunk_len})",
                        path.display()
                    )));
                }
                let mut fmt_buf = [0u8; 16];
                read_exact_wav(reader, &mut fmt_buf, path, "truncated WAV fmt chunk")?;
                let format_tag = u16::from_le_bytes([fmt_buf[0], fmt_buf[1]]);
                let channels = u16::from_le_bytes([fmt_buf[2], fmt_buf[3]]);
                let sample_rate =
                    u32::from_le_bytes([fmt_buf[4], fmt_buf[5], fmt_buf[6], fmt_buf[7]]);
                // `n_bytes_per_sec` (bytes 8..12) is intentionally not rejected when
                // inaccurate on quirky DAW exports.
                let block_align = u16::from_le_bytes([fmt_buf[12], fmt_buf[13]]);
                let mut bits_per_sample = u16::from_le_bytes([fmt_buf[14], fmt_buf[15]]);

                if channels == 0 || sample_rate == 0 {
                    return Err(SonaraError::Decode(format!(
                        "{}: invalid WAV channel count ({channels}) or sample rate ({sample_rate})",
                        path.display()
                    )));
                }
                if block_align == 0 || block_align % channels != 0 {
                    return Err(SonaraError::Decode(format!(
                        "{}: invalid WAV block_align ({block_align}) for {channels} channels",
                        path.display()
                    )));
                }
                let bytes_per_sample = block_align / channels;
                if bits_per_sample == 0
                    || u32::from(bits_per_sample) > u32::from(bytes_per_sample) * 8
                {
                    return Err(SonaraError::Decode(format!(
                        "{}: invalid WAV bits_per_sample ({bits_per_sample}) for {bytes_per_sample}-byte sample",
                        path.display()
                    )));
                }

                let mut consumed: u64 = 16;
                let sample_format = match format_tag {
                    0x0001 => WavSampleFormat::Int,
                    0x0003 => WavSampleFormat::Float,
                    0xFFFE => {
                        if chunk_len < 40 {
                            return Err(SonaraError::Decode(format!(
                                "{}: truncated WAVE_FORMAT_EXTENSIBLE fmt chunk ({chunk_len})",
                                path.display()
                            )));
                        }
                        let mut ext = [0u8; 24];
                        read_exact_wav(
                            reader,
                            &mut ext,
                            path,
                            "truncated WAVE_FORMAT_EXTENSIBLE header",
                        )?;
                        consumed = 40;
                        let cb_size = u16::from_le_bytes([ext[0], ext[1]]);
                        if cb_size < 22 {
                            return Err(SonaraError::Decode(format!(
                                "{}: invalid WAVE_FORMAT_EXTENSIBLE cbSize ({cb_size})",
                                path.display()
                            )));
                        }
                        let valid_bits = u16::from_le_bytes([ext[2], ext[3]]);
                        if valid_bits > 0 {
                            if u32::from(valid_bits) > u32::from(bytes_per_sample) * 8 {
                                return Err(SonaraError::Decode(format!(
                                    "{}: WAV valid_bits_per_sample ({valid_bits}) exceeds container width ({})",
                                    path.display(),
                                    u32::from(bytes_per_sample) * 8
                                )));
                            }
                            bits_per_sample = valid_bits;
                        }
                        let subformat = &ext[8..24];
                        if subformat == KSDATAFORMAT_SUBTYPE_PCM {
                            WavSampleFormat::Int
                        } else if subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                            WavSampleFormat::Float
                        } else {
                            return Err(SonaraError::UnsupportedFormat(format!(
                                "{}: unsupported WAVE_FORMAT_EXTENSIBLE subformat",
                                path.display()
                            )));
                        }
                    }
                    other => {
                        return Err(SonaraError::UnsupportedFormat(format!(
                            "{}: unsupported WAV format tag 0x{other:04x}",
                            path.display()
                        )));
                    }
                };

                if !is_supported_wav_sample_layout(sample_format, bytes_per_sample, bits_per_sample)
                {
                    return Err(SonaraError::UnsupportedFormat(format!(
                        "{}: unsupported WAV sample layout ({sample_format:?}, {bytes_per_sample} bytes, {bits_per_sample} bits)",
                        path.display()
                    )));
                }

                skip_exact_wav(reader, padded_len - consumed, path, "truncated WAV fmt chunk")?;
                pos = pos.checked_add(padded_len).ok_or_else(|| {
                    SonaraError::Decode(format!("{}: WAV chunk offset overflow", path.display()))
                })?;
                fmt_header = Some((
                    sample_format,
                    channels,
                    sample_rate,
                    block_align,
                    bytes_per_sample,
                    bits_per_sample,
                ));
            }
            b"data" => {
                let Some((
                    sample_format,
                    channels,
                    sample_rate,
                    block_align,
                    bytes_per_sample,
                    bits_per_sample,
                )) = fmt_header
                else {
                    return Err(SonaraError::Decode(format!(
                        "{}: WAV data chunk before fmt chunk",
                        path.display()
                    )));
                };
                if u64::from(chunk_len) % u64::from(block_align) != 0 {
                    return Err(SonaraError::Decode(format!(
                        "{}: WAV data chunk length ({chunk_len}) is not a multiple of block_align ({block_align})",
                        path.display()
                    )));
                }
                return Ok(WavHeader {
                    sample_format,
                    channels,
                    sample_rate,
                    block_align,
                    bytes_per_sample,
                    bits_per_sample,
                    data_len: chunk_len,
                    data_offset: pos,
                });
            }
            _ => {
                // RIFF chunks are word-aligned: odd lengths carry one trailing pad byte.
                // Handles `fact` of any length, `JUNK`, `LIST`, `bext`, `id3 `, etc.
                skip_exact_wav(reader, padded_len, path, "truncated WAV chunk")?;
                pos = pos.checked_add(padded_len).ok_or_else(|| {
                    SonaraError::Decode(format!("{}: WAV chunk offset overflow", path.display()))
                })?;
            }
        }
    }
}

#[cfg(feature = "native-wav")]
#[inline(always)]
fn decode_wav_sample_bytes(
    b: &[u8],
    sample_format: WavSampleFormat,
    bytes_per_sample: u16,
    bits_per_sample: u16,
    scale: Float,
) -> Float {
    match (sample_format, bytes_per_sample, bits_per_sample) {
        (WavSampleFormat::Int, 1, 8) => i32::from(i16::from(b[0]) - 128) as Float * scale,
        (WavSampleFormat::Int, 2, 16) => i32::from(i16::from_le_bytes([b[0], b[1]])) as Float * scale,
        (WavSampleFormat::Int, 3, 24) => {
            (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as Float * scale
        }
        (WavSampleFormat::Int, 4, 24) => {
            ((i32::from_le_bytes([b[0], b[1], b[2], b[3]]) << 8) >> 8) as Float * scale
        }
        (WavSampleFormat::Int, 4, 32) => {
            i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as Float * scale
        }
        (WavSampleFormat::Float, 4, 32) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as Float,
        (WavSampleFormat::Float, 8, 64) => {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as Float
        }
        _ => unreachable!("validated by parse_wav_header"),
    }
}

/// Load WAV file directly into planar channels using the native RIFF/WAV
/// header parser and 240 KiB block reader.
#[cfg(feature = "native-wav")]
fn load_wav(path: &Path) -> Result<(DecodedChannels, u32)> {
    let file = std::fs::File::open(path)
        .map_err(|e| SonaraError::AudioFile(format!("{}: {e}", path.display())))?;
    let file_len = file.metadata().map_or(0, |m| m.len());
    let mut reader = std::io::BufReader::with_capacity(256 * 1024, file);
    let header = parse_wav_header(&mut reader, path)?;

    let n_channels = usize::from(header.channels);
    // Pre-reserve per channel once, capped by what the file on disk can actually hold.
    let available_bytes = file_len.saturating_sub(header.data_offset);
    let expected_bytes = u64::from(header.data_len).min(available_bytes);
    let expected_frames = (expected_bytes / u64::from(header.block_align)) as usize;
    let mut channels: Vec<Vec<Float>> = (0..n_channels)
        .map(|_| {
            let mut v = Vec::new();
            let _ = v.try_reserve_exact(expected_frames);
            v
        })
        .collect();

    let block_align = usize::from(header.block_align);
    let bps_bytes = usize::from(header.bytes_per_sample);
    let chunk_cap = (WAV_CHUNK_BYTES / block_align).max(1) * block_align;
    let mut raw = vec![0u8; chunk_cap];
    let mut remaining_bytes = header.data_len as usize;
    let scale = match header.sample_format {
        WavSampleFormat::Int => 1.0 / (1u64 << (header.bits_per_sample - 1)) as Float,
        WavSampleFormat::Float => 1.0,
    };

    while remaining_bytes > 0 {
        let want = remaining_bytes.min(chunk_cap);
        let chunk = &mut raw[..want];
        read_exact_wav(&mut reader, chunk, path, "truncated WAV data chunk")?;
        let chunk_frames = want / block_align;

        match channels.as_mut_slice() {
            [mono] => match (
                header.sample_format,
                header.bytes_per_sample,
                header.bits_per_sample,
            ) {
                (WavSampleFormat::Int, 1, 8) => {
                    mono.extend(
                        chunk
                            .iter()
                            .map(|&b| i32::from(i16::from(b) - 128) as Float * scale),
                    );
                }
                (WavSampleFormat::Int, 2, 16) => {
                    mono.extend(
                        chunk
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&b| i32::from(i16::from_le_bytes(b)) as Float * scale),
                    );
                }
                (WavSampleFormat::Int, 3, 24) => {
                    mono.extend(chunk.as_chunks::<3>().0.iter().map(|b| {
                        (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as Float * scale
                    }));
                }
                (WavSampleFormat::Int, 4, 24) => {
                    mono.extend(chunk.as_chunks::<4>().0.iter().map(|&b| {
                        ((i32::from_le_bytes(b) << 8) >> 8) as Float * scale
                    }));
                }
                (WavSampleFormat::Int, 4, 32) => {
                    mono.extend(
                        chunk
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&b| i32::from_le_bytes(b) as Float * scale),
                    );
                }
                (WavSampleFormat::Float, 4, 32) => {
                    mono.extend(
                        chunk
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&b| f32::from_le_bytes(b) as Float),
                    );
                }
                (WavSampleFormat::Float, 8, 64) => {
                    mono.extend(
                        chunk
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|&b| f64::from_le_bytes(b) as Float),
                    );
                }
                _ => unreachable!("validated by parse_wav_header"),
            },
            [left, right] => {
                left.reserve(chunk_frames);
                right.reserve(chunk_frames);
                match (
                    header.sample_format,
                    header.bytes_per_sample,
                    header.bits_per_sample,
                ) {
                    (WavSampleFormat::Int, 2, 16) => {
                        for f in chunk.as_chunks::<4>().0 {
                            left.push(i32::from(i16::from_le_bytes([f[0], f[1]])) as Float * scale);
                            right.push(i32::from(i16::from_le_bytes([f[2], f[3]])) as Float * scale);
                        }
                    }
                    (WavSampleFormat::Int, 3, 24) => {
                        for f in chunk.as_chunks::<6>().0 {
                            left.push(
                                (i32::from_le_bytes([0, f[0], f[1], f[2]]) >> 8) as Float * scale,
                            );
                            right.push(
                                (i32::from_le_bytes([0, f[3], f[4], f[5]]) >> 8) as Float * scale,
                            );
                        }
                    }
                    (WavSampleFormat::Int, 4, 32) => {
                        for f in chunk.as_chunks::<8>().0 {
                            left.push(i32::from_le_bytes([f[0], f[1], f[2], f[3]]) as Float * scale);
                            right.push(
                                i32::from_le_bytes([f[4], f[5], f[6], f[7]]) as Float * scale,
                            );
                        }
                    }
                    (WavSampleFormat::Float, 4, 32) => {
                        for f in chunk.as_chunks::<8>().0 {
                            left.push(f32::from_le_bytes([f[0], f[1], f[2], f[3]]) as Float);
                            right.push(f32::from_le_bytes([f[4], f[5], f[6], f[7]]) as Float);
                        }
                    }
                    (fmt, bytes, bits) => {
                        for f in chunk.chunks_exact(block_align) {
                            left.push(decode_wav_sample_bytes(
                                &f[..bps_bytes],
                                fmt,
                                bytes,
                                bits,
                                scale,
                            ));
                            right.push(decode_wav_sample_bytes(
                                &f[bps_bytes..],
                                fmt,
                                bytes,
                                bits,
                                scale,
                            ));
                        }
                    }
                }
            }
            chs => {
                for ch in chs.iter_mut() {
                    ch.reserve(chunk_frames);
                }
                for f in chunk.chunks_exact(block_align) {
                    for (c, ch) in chs.iter_mut().enumerate() {
                        let off = c * bps_bytes;
                        ch.push(decode_wav_sample_bytes(
                            &f[off..off + bps_bytes],
                            header.sample_format,
                            header.bytes_per_sample,
                            header.bits_per_sample,
                            scale,
                        ));
                    }
                }
            }
        }
        remaining_bytes -= want;
    }

    Ok((DecodedChannels::from_planes(channels), header.sample_rate))
}

/// Preserve the public error category when both WAV backends fail for the same
/// reason while retaining both diagnostics. In particular, a missing or
/// unreadable file remains an I/O error instead of being reported as corrupt
/// audio merely because the fallback was attempted.
#[cfg(feature = "native-wav")]
fn combine_wav_errors(
    path: &Path,
    wav_err: SonaraError,
    symphonia_err: SonaraError,
) -> SonaraError {
    let message = format!(
        "{}: WAV decode failed with native WAV reader ({wav_err}); \
         Symphonia 0.6 fallback failed ({symphonia_err})",
        path.display(),
    );
    match (&wav_err, &symphonia_err) {
        (SonaraError::AudioFile(_), SonaraError::AudioFile(_)) => SonaraError::AudioFile(message),
        (SonaraError::UnsupportedFormat(_), SonaraError::UnsupportedFormat(_)) => {
            SonaraError::UnsupportedFormat(message)
        }
        _ => SonaraError::Decode(message),
    }
}

/// Map a symphonia error into the most appropriate `SonaraError` variant,
/// annotating it with the file path, a stage label, and (when known) the
/// container/codec that was in play so batch callers get an actionable message.
fn map_symphonia_err(
    path: &Path,
    stage: &str,
    codec: Option<&str>,
    err: symphonia::core::errors::Error,
) -> SonaraError {
    use symphonia::core::errors::Error as SymErr;

    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("?");
    let codec = codec.unwrap_or("unknown");
    let ctx = format!(
        "{} (container='{}', codec='{}', stage={}): {}",
        path.display(),
        ext,
        codec,
        stage,
        err
    );
    match err {
        // The probe/codec registry does not recognize this container or codec.
        SymErr::Unsupported(_) => SonaraError::UnsupportedFormat(ctx),
        // Underlying filesystem/stream I/O problem (not a clean EOF).
        SymErr::IoError(_) => SonaraError::AudioFile(ctx),
        // Malformed bitstream, reset required, limit exceeded, seek error → decode.
        _ => SonaraError::Decode(ctx),
    }
}

/// Human-readable short name for a symphonia codec type, if registered.
fn codec_short_name(codec: symphonia::core::codecs::audio::AudioCodecId) -> Option<&'static str> {
    symphonia::default::get_codecs()
        .get_audio_decoder(codec)
        .map(|d| d.codec.info.short_name)
}

/// 256 KiB buffered `MediaSource` wrapper for Symphonia file I/O.
///
/// Symphonia's `MediaSourceStream` caps reads at `MAX_BLOCK_LEN = 32 KiB`;
/// wrapping the file in a 256 KiB `BufReader` cuts OS read syscalls by 8x on
/// cold/HDD/network drives while preserving `is_seekable() == true` and exact
/// `byte_len()`.
struct BufferedFile {
    inner: std::io::BufReader<std::fs::File>,
    len: Option<u64>,
}

impl BufferedFile {
    fn open(path: &Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata().ok().map(|m| m.len());
        Ok(Self {
            inner: std::io::BufReader::with_capacity(256 * 1024, file),
            len,
        })
    }
}

impl std::io::Read for BufferedFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl std::io::Seek for BufferedFile {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl symphonia::core::io::MediaSource for BufferedFile {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        self.len
    }
}

/// Probe enabled container formats without registering Symphonia metadata readers.
///
/// This prevents leading and trailing tag/visual probing when callers did not
/// request tags, while retaining every format reader enabled for SONARA.
fn probe_symphonia_without_metadata<'s>(
    hint: &symphonia::core::formats::probe::Hint,
    mss: symphonia::core::io::MediaSourceStream<'s>,
) -> symphonia::core::errors::Result<Box<dyn symphonia::core::formats::FormatReader + 's>> {
    static NO_META_PROBE: std::sync::OnceLock<symphonia::core::formats::probe::Probe> =
        std::sync::OnceLock::new();
    let probe = NO_META_PROBE.get_or_init(|| {
        let mut probe = symphonia::core::formats::probe::Probe::new();
        // `register_enabled_formats` also registers the optional APE and ID3
        // metadata readers. Register SONARA's enabled container readers directly
        // so this branch performs no separate metadata probing.
        probe.register_format::<symphonia::default::formats::AdtsReader<'_>>();
        probe.register_format::<symphonia::default::formats::CafReader<'_>>();
        probe.register_format::<symphonia::default::formats::FlacReader<'_>>();
        probe.register_format::<symphonia::default::formats::IsoMp4Reader<'_>>();
        probe.register_format::<symphonia::default::formats::MpaReader<'_>>();
        probe.register_format::<symphonia::default::formats::AiffReader<'_>>();
        probe.register_format::<symphonia::default::formats::WavReader<'_>>();
        probe.register_format::<symphonia::default::formats::OggReader<'_>>();
        probe.register_format::<symphonia::default::formats::MkvReader<'_>>();
        probe
    });
    probe.probe(
        hint,
        mss,
        symphonia::core::formats::FormatOptions::default(),
        symphonia::core::meta::MetadataOptions::default(),
    )
}

/// Move `mss` past the ID3v2 tags at its start (taggers may stack several) without reading
/// their frames, so the tag-less probe cannot sync on tag bytes such as a UTF-16 BOM `FF FE`,
/// which is also an MPEG Layer I sync word. Stays at the start when no tag is found or a tag
/// claims to run past the end of the stream.
fn skip_leading_id3v2(mss: &mut symphonia::core::io::MediaSourceStream<'_>) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};

    let end = symphonia::core::io::MediaSource::byte_len(mss);
    let mut offset = mss.stream_position()?;
    let mut header = [0_u8; 10];
    loop {
        if mss.read_exact(&mut header).is_err() {
            break;
        }
        let synchsafe = header[6..10].iter().all(|b| b & 0x80 == 0);
        if &header[..3] != b"ID3"
            || !(2..=4).contains(&header[3])
            || header[4] == 0xFF
            || !synchsafe
        {
            break;
        }
        let size = header[6..10]
            .iter()
            .fold(0_u64, |acc, &b| (acc << 7) | u64::from(b));
        let footer = if header[5] & 0x10 != 0 { 10 } else { 0 };
        let next = offset + 10 + size + footer;
        if end.is_some_and(|end| next > end) {
            break;
        }
        offset = next;
        mss.seek(SeekFrom::Start(offset))?;
    }
    mss.seek(SeekFrom::Start(offset))?;
    Ok(())
}

struct SymphoniaStream {
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::audio::AudioDecoder>,
    track_id: u32,
    codec_params: symphonia::core::codecs::audio::AudioCodecParameters,
    codec_name: Option<&'static str>,
    sr: u32,
    n_channels: usize,
    estimated_frames: Option<u64>,
    tags: Option<TrackTags>,
}

/// Probe a file with Symphonia 0.6, resolve the default audio track and
/// decoder, and optionally collect metadata tags.
fn open_symphonia_stream(path: &Path, want_tags: bool) -> Result<SymphoniaStream> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = BufferedFile::open(path)
        .map_err(|e| SonaraError::AudioFile(format!("{}: {}", path.display(), e)))?;
    let mut mss = MediaSourceStream::new(Box::new(file), Default::default());
    if !want_tags {
        skip_leading_id3v2(&mut mss)
            .map_err(|e| SonaraError::AudioFile(format!("{}: {}", path.display(), e)))?;
    }

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probe_result = if want_tags {
        symphonia::default::get_probe().probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
    } else {
        probe_symphonia_without_metadata(&hint, mss)
    };
    let mut format: Box<dyn FormatReader> = match probe_result {
        Ok(format) => format,
        Err(probe_err)
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mp3")) =>
        {
            // Generic probing stops at the first recognized marker. That can
            // make valid MP3 audio unavailable when an ID3 frame is malformed,
            // or when junk before the first MPEG frame resembles ADTS. Retry
            // the extension-confirmed stream with the MP3 reader, which
            // resynchronizes to consecutive MPEG frames and bypasses metadata.
            let file = BufferedFile::open(path)
                .map_err(|e| SonaraError::AudioFile(format!("{}: {}", path.display(), e)))?;
            let mss = MediaSourceStream::new(Box::new(file), Default::default());
            match symphonia::default::formats::MpaReader::try_new(mss, FormatOptions::default()) {
                Ok(reader) => Box::new(reader),
                // Keep the original probe diagnostic when explicit MP3
                // recovery also rejects the stream.
                Err(_) => return Err(map_symphonia_err(path, "probe", None, probe_err)),
            }
        }
        Err(e) => return Err(map_symphonia_err(path, "probe", None, e)),
    };

    let (track_id, codec_params, estimated_frames) = {
        let track = format.default_track(TrackType::Audio).ok_or_else(|| {
            SonaraError::Decode(format!("{}: no audio track found", path.display()))
        })?;
        let codec_params = track
            .codec_params
            .as_ref()
            .and_then(|params| params.audio())
            .cloned()
            .ok_or_else(|| {
                SonaraError::Decode(format!(
                    "{}: missing audio codec parameters",
                    path.display()
                ))
            })?;
        (track.id, codec_params, track.num_frames)
    };

    let codec_name = codec_short_name(codec_params.codec);
    let sr = codec_params.sample_rate.ok_or_else(|| {
        SonaraError::Decode(format!(
            "{} (codec='{}'): missing sample rate in stream header",
            path.display(),
            codec_name.unwrap_or("unknown"),
        ))
    })?;
    let n_channels = codec_params
        .channels
        .as_ref()
        .map(|c| c.count())
        .unwrap_or(1);
    if n_channels == 0 {
        return Err(SonaraError::Decode(format!(
            "{} (codec='{}'): stream has zero channels",
            path.display(),
            codec_name.unwrap_or("unknown"),
        )));
    }

    // In Symphonia 0.6, metadata discovered while probing is queued directly
    // on the format reader. Merge all currently available revisions newest
    // first, including track-specific metadata, so the newest value per field wins.
    let tags = if want_tags {
        let mut t = TrackTags::default();
        merge_format_metadata(&mut *format, track_id, &mut t);
        Some(t)
    } else {
        None
    };

    let decoder_options = AudioDecoderOptions::default();
    let decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&codec_params, &decoder_options)
        .map_err(|e| map_symphonia_err(path, "codec-init", codec_name, e))?;

    Ok(SymphoniaStream {
        format,
        decoder,
        track_id,
        codec_params,
        codec_name,
        sr,
        n_channels,
        estimated_frames,
        tags,
    })
}

/// Check whether a decoded Symphonia audio buffer contains any non-finite
/// sample once represented as `Float` (O(1) `false` for all integer codecs).
fn any_non_finite_buffer(buf: &symphonia::core::audio::GenericAudioBufferRef<'_>) -> bool {
    use symphonia::core::audio::{Audio, GenericAudioBufferRef};
    match buf {
        GenericAudioBufferRef::F32(b) => b.iter_planes().any(|p| p.iter().any(|s| !s.is_finite())),
        GenericAudioBufferRef::F64(b) => b
            .iter_planes()
            .any(|p| p.iter().any(|&s| !(s as Float).is_finite())),
        _ => false,
    }
}

/// Copy Symphonia's natively planar AudioBuffer directly into each channel
/// vector (zero interleave shuffle, zero scratch buffer).
fn append_decoded_planar(
    decoded: &symphonia::core::audio::GenericAudioBufferRef<'_>,
    channels: &mut [Vec<Float>],
) {
    let frames = decoded.frames();
    if frames == 0 {
        return;
    }
    match channels {
        [c0] => {
            let old = c0.len();
            c0.resize(old + frames, 0.0);
            decoded.copy_to_slice_planar(&mut [&mut c0[old..]]);
        }
        [c0, c1] => {
            let old = c0.len();
            c0.resize(old + frames, 0.0);
            c1.resize(old + frames, 0.0);
            decoded.copy_to_slice_planar(&mut [&mut c0[old..], &mut c1[old..]]);
        }
        chs => {
            let old = chs[0].len();
            let new_len = old + frames;
            for ch in chs.iter_mut() {
                ch.resize(new_len, 0.0);
            }
            let mut dst: Vec<&mut [Float]> =
                chs.iter_mut().map(|ch| &mut ch[old..new_len]).collect();
            decoded.copy_to_slice_planar(&mut dst);
        }
    }
}

/// Batch and chunk sizes for single-file parallel FLAC decoding.
///
/// Measured on 7 real FLACs (`paths15.txt`): `FlacDecoder::decode` is 73.1% of
/// FLAC decode time and is stateless across packets. Batch=128 / chunk=8 cuts
/// single-file FLAC decode from 2859 ms to 1108 ms (2.58x) with bit-identical
/// output, while `rayon::current_thread_index().is_none()` keeps `analyze_batch`
/// on sequential per-worker decode so large batches avoid allocator/L3 contention.
const FLAC_PAR_BATCH_PACKETS: usize = 128;
const FLAC_PAR_CHUNK_PACKETS: usize = 8;

struct SymphoniaDecodeCtx<'a> {
    path: &'a Path,
    codec_params: &'a symphonia::core::codecs::audio::AudioCodecParameters,
    codec_name: Option<&'static str>,
    n_channels: usize,
}

/// Decode one packet into `channels`, updating skip/error counters identically
/// in both sequential and parallel-chunk FLAC loops (`D-AUDIO-08`, `I-AUDIO-08`).
fn decode_one_symphonia_packet(
    ctx: &SymphoniaDecodeCtx<'_>,
    decoder: &mut Box<dyn symphonia::core::codecs::audio::AudioDecoder>,
    packet: &symphonia::core::packet::Packet,
    channels: &mut [Vec<Float>],
    skipped_packets: &mut usize,
    first_decode_err: &mut Option<SonaraError>,
) -> Result<()> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;

    let decoded = match decoder.decode(packet) {
        Ok(d) => d,
        Err(e @ symphonia::core::errors::Error::DecodeError(_)) => {
            *skipped_packets += 1;
            if first_decode_err.is_none() {
                *first_decode_err = Some(map_symphonia_err(ctx.path, "decode", ctx.codec_name, e));
            }
            return Ok(());
        }
        Err(symphonia::core::errors::Error::ResetRequired) => {
            *skipped_packets += 1;
            *decoder = symphonia::default::get_codecs()
                .make_audio_decoder(ctx.codec_params, &AudioDecoderOptions::default())
                .map_err(|e| map_symphonia_err(ctx.path, "codec-init", ctx.codec_name, e))?;
            return Ok(());
        }
        Err(e) => return Err(map_symphonia_err(ctx.path, "decode", ctx.codec_name, e)),
    };

    let n_planes = decoded.num_planes();
    if n_planes != ctx.n_channels {
        return Err(SonaraError::Decode(format!(
            "{} (container='{}', codec='{}', stage=decode): packet plane count ({n_planes}) != stream channels ({})",
            ctx.path.display(),
            ctx.path.extension().and_then(|e| e.to_str()).unwrap_or("?"),
            ctx.codec_name.unwrap_or("unknown"),
            ctx.n_channels,
        )));
    }
    append_decoded_planar(&decoded, channels);
    Ok(())
}

struct FlacChunkResult {
    planes: Vec<Vec<Float>>,
    skipped: usize,
    first_err: Option<SonaraError>,
    fatal_err: Option<SonaraError>,
}

/// Decode a batch of self-contained FLAC packets in parallel chunks and merge
/// results in deterministic stream order with identical error/skip semantics.
fn decode_flac_batch_parallel(
    ctx: &SymphoniaDecodeCtx<'_>,
    batch: &[symphonia::core::packet::Packet],
    chunk_packets: usize,
    channels: &mut [Vec<Float>],
    skipped_packets: &mut usize,
    first_decode_err: &mut Option<SonaraError>,
) -> Result<()> {
    use rayon::prelude::*;
    use symphonia::core::codecs::audio::AudioDecoderOptions;

    let chunk_size = chunk_packets.max(1);
    let results: Vec<FlacChunkResult> = batch
        .par_chunks(chunk_size)
        .map(|pkts| {
            let mut decoder = match symphonia::default::get_codecs()
                .make_audio_decoder(ctx.codec_params, &AudioDecoderOptions::default())
            {
                Ok(d) => d,
                Err(e) => {
                    return FlacChunkResult {
                        planes: Vec::new(),
                        skipped: 0,
                        first_err: None,
                        fatal_err: Some(map_symphonia_err(
                            ctx.path,
                            "codec-init",
                            ctx.codec_name,
                            e,
                        )),
                    };
                }
            };
            let mut planes: Vec<Vec<Float>> = (0..ctx.n_channels)
                .map(|_| {
                    let mut v = Vec::new();
                    let _ = v.try_reserve(pkts.len().saturating_mul(4096));
                    v
                })
                .collect();
            let mut skipped: usize = 0;
            let mut first_err: Option<SonaraError> = None;

            for packet in pkts {
                if let Err(err) = decode_one_symphonia_packet(
                    ctx,
                    &mut decoder,
                    packet,
                    &mut planes,
                    &mut skipped,
                    &mut first_err,
                ) {
                    return FlacChunkResult {
                        planes: Vec::new(),
                        skipped,
                        first_err,
                        fatal_err: Some(err),
                    };
                }
            }

            FlacChunkResult {
                planes,
                skipped,
                first_err,
                fatal_err: None,
            }
        })
        .collect();

    for chunk in results {
        if let Some(err) = chunk.fatal_err {
            return Err(err);
        }
        *skipped_packets += chunk.skipped;
        if first_decode_err.is_none() {
            *first_decode_err = chunk.first_err;
        }
        for (dst, src) in channels.iter_mut().zip(chunk.planes) {
            dst.extend_from_slice(&src);
        }
    }
    Ok(())
}

/// Decode an audio file via Symphonia 0.6 (FLAC, MP3, M4A, OGG, AIFF, etc.) into
/// planar channels.
///
/// When `want_tags` is `true`, container/stream metadata tags are also collected
/// (see [`TrackTags`]); when `false`, Symphonia metadata readers are not probed.
fn load_symphonia(path: &Path, want_tags: bool) -> Result<(DecodedChannels, u32, Option<TrackTags>)> {
    load_symphonia_inner(
        path,
        want_tags,
        rayon::current_thread_index().is_none(),
        FLAC_PAR_CHUNK_PACKETS,
    )
}

fn load_symphonia_inner(
    path: &Path,
    want_tags: bool,
    allow_parallel_flac: bool,
    flac_chunk_packets: usize,
) -> Result<(DecodedChannels, u32, Option<TrackTags>)> {
    let SymphoniaStream {
        mut format,
        mut decoder,
        track_id,
        codec_params,
        codec_name,
        sr,
        n_channels,
        estimated_frames,
        tags,
    } = open_symphonia_stream(path, want_tags)?;

    let ctx = SymphoniaDecodeCtx {
        path,
        codec_params: &codec_params,
        codec_name,
        n_channels,
    };

    // Pre-allocate one planar buffer per channel with estimated capacity.
    // A damaged header can claim more than memory holds, and `with_capacity`
    // would end the process. Ignore a refusal: buffers then grow while decoding.
    let estimated_frames_per_ch = estimated_frames
        .map(|f| f as usize)
        .unwrap_or(sr as usize * 300); // fallback: 5 min
    let mut channels: Vec<Vec<Float>> = (0..n_channels)
        .map(|_| {
            let mut v = Vec::new();
            let _ = v.try_reserve_exact(estimated_frames_per_ch);
            v
        })
        .collect();

    // Packet-level decode tolerance: symphonia classifies bitstream-local
    // defects (e.g. mpa "invalid main_data offset" or huffman overruns in
    // MP3s with a damaged bit reservoir) as recoverable `DecodeError` — the
    // decoder remains usable and subsequent packets can decode normally.
    // Such packets are skipped rather than failing the whole file; every
    // other error stays fatal. Guardrails after the loop ensure a stream
    // where nothing decoded still surfaces its decode error.
    let mut skipped_packets: usize = 0;
    let mut first_decode_err: Option<SonaraError> = None;

    let use_parallel_flac = allow_parallel_flac
        && codec_params.codec == symphonia::core::codecs::audio::well_known::CODEC_ID_FLAC;

    if use_parallel_flac {
        let mut batch = Vec::with_capacity(FLAC_PAR_BATCH_PACKETS);
        loop {
            let packet = match format.next_packet() {
                Ok(Some(p)) => p,
                Ok(None) => break,
                Err(e) => return Err(map_symphonia_err(path, "demux", codec_name, e)),
            };
            if packet.track_id != track_id {
                continue;
            }
            batch.push(packet);
            if batch.len() >= FLAC_PAR_BATCH_PACKETS {
                decode_flac_batch_parallel(
                    &ctx,
                    &batch,
                    flac_chunk_packets,
                    &mut channels,
                    &mut skipped_packets,
                    &mut first_decode_err,
                )?;
                batch.clear();
            }
        }
        if !batch.is_empty() {
            if batch.len() > flac_chunk_packets.max(1) {
                decode_flac_batch_parallel(
                    &ctx,
                    &batch,
                    flac_chunk_packets,
                    &mut channels,
                    &mut skipped_packets,
                    &mut first_decode_err,
                )?;
            } else {
                for packet in &batch {
                    decode_one_symphonia_packet(
                        &ctx,
                        &mut decoder,
                        packet,
                        &mut channels,
                        &mut skipped_packets,
                        &mut first_decode_err,
                    )?;
                }
            }
        }
    } else {
        loop {
            let packet = match format.next_packet() {
                Ok(Some(p)) => p,
                Ok(None) => break,
                Err(e) => return Err(map_symphonia_err(path, "demux", codec_name, e)),
            };
            if packet.track_id != track_id {
                continue;
            }
            decode_one_symphonia_packet(
                &ctx,
                &mut decoder,
                &packet,
                &mut channels,
                &mut skipped_packets,
                &mut first_decode_err,
            )?;
        }
    }

    // Guardrails for the tolerant path (zero cost when nothing was skipped):
    // the recovered stream must still be genuine audio — non-empty, finite PCM.
    if skipped_packets > 0 {
        let ctx = |msg: String| {
            SonaraError::Decode(format!(
                "{} (container='{}', codec='{}', stage=decode): {}",
                path.display(),
                path.extension().and_then(|e| e.to_str()).unwrap_or("?"),
                codec_name.unwrap_or("unknown"),
                msg,
            ))
        };
        if channels[0].is_empty() {
            return Err(first_decode_err.unwrap_or_else(|| {
                ctx(format!("all {skipped_packets} packets failed to decode"))
            }));
        }
        if channels.iter().any(|ch| ch.iter().any(|s| !s.is_finite())) {
            return Err(ctx(format!(
                "non-finite samples after skipping {skipped_packets} damaged packets"
            )));
        }
    }

    Ok((DecodedChannels::from_planes(channels), sr, tags))
}

/// Count decoded frames and return `(n_frames, sr)` via Symphonia without
/// allocating or converting a full-track PCM buffer, while preserving exact
/// agreement with [`load_symphonia`] (including `I-AUDIO-08` damaged-packet
/// skipping and finiteness guardrails).
fn frames_and_rate_symphonia(path: &Path) -> Result<(usize, u32)> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;

    let SymphoniaStream {
        mut format,
        mut decoder,
        track_id,
        codec_params,
        codec_name,
        sr,
        n_channels,
        ..
    } = open_symphonia_stream(path, false)?;

    let decoder_options = AudioDecoderOptions::default();
    let mut total_frames: usize = 0;
    let mut skipped_packets: usize = 0;
    let mut first_decode_err: Option<SonaraError> = None;
    let mut saw_non_finite = false;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(e) => return Err(map_symphonia_err(path, "demux", codec_name, e)),
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(e @ symphonia::core::errors::Error::DecodeError(_)) => {
                skipped_packets += 1;
                if first_decode_err.is_none() {
                    first_decode_err = Some(map_symphonia_err(path, "decode", codec_name, e));
                }
                continue;
            }
            Err(symphonia::core::errors::Error::ResetRequired) => {
                skipped_packets += 1;
                decoder = symphonia::default::get_codecs()
                    .make_audio_decoder(&codec_params, &decoder_options)
                    .map_err(|e| map_symphonia_err(path, "codec-init", codec_name, e))?;
                continue;
            }
            Err(e) => return Err(map_symphonia_err(path, "decode", codec_name, e)),
        };

        let n_planes = decoded.num_planes();
        if n_planes != n_channels {
            return Err(SonaraError::Decode(format!(
                "{} (container='{}', codec='{}', stage=decode): packet plane count ({n_planes}) != stream channels ({n_channels})",
                path.display(),
                path.extension().and_then(|e| e.to_str()).unwrap_or("?"),
                codec_name.unwrap_or("unknown"),
            )));
        }
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        total_frames += frames;
        if !saw_non_finite && any_non_finite_buffer(&decoded) {
            saw_non_finite = true;
        }
    }

    if skipped_packets > 0 {
        let ctx = |msg: String| {
            SonaraError::Decode(format!(
                "{} (container='{}', codec='{}', stage=decode): {}",
                path.display(),
                path.extension().and_then(|e| e.to_str()).unwrap_or("?"),
                codec_name.unwrap_or("unknown"),
                msg,
            ))
        };
        if total_frames == 0 {
            return Err(first_decode_err.unwrap_or_else(|| {
                ctx(format!("all {skipped_packets} packets failed to decode"))
            }));
        }
        if saw_non_finite {
            return Err(ctx(format!(
                "non-finite samples after skipping {skipped_packets} damaged packets"
            )));
        }
    }

    Ok((total_frames, sr))
}

/// Frames per channel and native sample rate: from the header of a WAV file whose
/// declared data payload fits within the file on disk (when `native-wav` is enabled
/// and not overridden via `SONARA_WAV_DECODER=symphonia`), or by counting decoded
/// frames via Symphonia without allocating a full-track PCM buffer.
fn frames_and_rate(path: &Path) -> Result<(usize, u32)> {
    #[cfg(feature = "native-wav")]
    {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case("wav") && use_native_wav_decoder() {
            let native_res: Result<(usize, u32)> = (|| {
                let file = std::fs::File::open(path)
                    .map_err(|e| SonaraError::AudioFile(format!("{}: {}", path.display(), e)))?;
                let file_len = file
                    .metadata()
                    .map_err(|e| SonaraError::AudioFile(format!("{}: {}", path.display(), e)))?
                    .len();
                let mut reader = std::io::BufReader::with_capacity(8 * 1024, file);
                let header = parse_wav_header(&mut reader, path)?;
                let available = file_len.saturating_sub(header.data_offset);
                if u64::from(header.data_len) > available {
                    return Err(SonaraError::Decode(format!(
                        "{}: WAV data truncated (expected {} bytes, only {} available)",
                        path.display(),
                        header.data_len,
                        available,
                    )));
                }
                let n_frames = (header.data_len / u32::from(header.block_align)) as usize;
                Ok((n_frames, header.sample_rate))
            })();
            match native_res {
                Ok(pair) => return Ok(pair),
                Err(native_err) => {
                    return frames_and_rate_symphonia(path)
                        .map_err(|symphonia_err| combine_wav_errors(path, native_err, symphonia_err));
                }
            }
        }
    }
    frames_and_rate_symphonia(path)
}

/// Get the duration of an audio file in seconds.
pub fn get_duration(path: &Path) -> Result<Float> {
    let (n_frames, sr) = frames_and_rate(path)?;
    Ok(n_frames as Float / sr as Float)
}

/// Get the native sample rate of an audio file.
pub fn get_samplerate(path: &Path) -> Result<u32> {
    Ok(frames_and_rate(path)?.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "native-wav")]
    #[test]
    fn test_native_wav_reads_data_after_odd_length_unknown_chunk() {
        let wav = &b"RIFF\x32\x00\x00\x00WAVE\
JUNK\x03\x00\x00\x00\x01\x02\x03\x00\
fmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00\
data\x02\x00\x00\x00\x34\x12"[..];

        let path = write_temp_wav("odd-junk", wav);
        let (decoded, sr) = load_wav(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((sr, decoded.n_channels()), (8_000, 1));
        assert_eq!(decoded.plane(0), &[0x1234_i32 as Float / 32768.0]);
    }

    #[test]
    fn test_get_duration_counts_frames_of_a_stereo_file_other_than_wav() {
        // AIFF, 2 channels of 16 bits at 8000 Hz, 4000 frames: half a second.
        let data_len = 4000 * 2 * 2;
        let mut aiff = b"FORM".to_vec();
        aiff.extend((4 + 26 + 16 + data_len as u32).to_be_bytes());
        aiff.extend(b"AIFFCOMM\x00\x00\x00\x12\x00\x02");
        aiff.extend(4000_u32.to_be_bytes());
        aiff.extend(b"\x00\x10\x40\x0b\xfa\x00\x00\x00\x00\x00\x00\x00SSND");
        aiff.extend((8 + data_len as u32).to_be_bytes());
        aiff.resize(aiff.len() + 8 + data_len, 0);
        let path = std::env::temp_dir().join(format!("sonara-duration-{}.aiff", std::process::id()));
        std::fs::write(&path, aiff).unwrap();
        let duration = get_duration(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(duration.unwrap(), 0.5);
    }

    #[test]
    fn length_and_rate_of_a_compressed_wav_agree_with_load() {
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/fallback-adpcm-ima.wav"
        ));
        let (y, sr) = load(path, 0, true, 0.0, 0.0).unwrap();
        assert_eq!(get_duration(path).unwrap(), y.len() as Float / sr as Float);
        assert_eq!(get_samplerate(path).unwrap(), sr);
    }

    #[test]
    fn test_wav_falls_back_to_symphonia_when_native_rejects_codec() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/fallback-adpcm-ima.wav"
        ));

        #[cfg(feature = "native-wav")]
        {
            let native_err = load_wav(path).expect_err(
                "the fixture must exercise the fallback rather than the native WAV reader",
            );
            assert!(
                matches!(native_err, SonaraError::UnsupportedFormat(_)),
                "expected an UnsupportedFormat rejection, got {native_err:?}"
            );
        }

        let (y, sr, tags) = load_with_tags(path, 8_000, true, 0.0, 0.0, true).unwrap();
        assert_eq!(sr, 8_000);
        assert_eq!(tags, None, "WAV fallback must preserve WAV tag semantics");
        assert!(!y.is_empty());
        assert!(y.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn test_wav_fallback_reports_both_decoder_errors() {
        let dir = std::env::temp_dir().join("sonara_wav_fallback_error_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("not-a-wave.wav");
        std::fs::write(&path, b"not a WAVE stream").unwrap();

        let error = load(&path, 8_000, true, 0.0, 0.0).unwrap_err();
        #[cfg(feature = "native-wav")]
        match error {
            SonaraError::Decode(message) => {
                assert!(
                    message.contains("WAV decode failed with native WAV reader"),
                    "{message}"
                );
                assert!(
                    message.contains("Symphonia 0.6 fallback failed"),
                    "{message}"
                );
            }
            other => panic!("expected combined WAV decode error, got {other:?}"),
        }
        #[cfg(not(feature = "native-wav"))]
        assert!(
            matches!(
                error,
                SonaraError::UnsupportedFormat(_) | SonaraError::Decode(_)
            ),
            "expected Symphonia error on invalid WAV, got {error:?}"
        );
    }

    #[test]
    fn test_wav_fallback_preserves_io_error_for_missing_file() {
        let path = std::env::temp_dir()
            .join("sonara_wav_fallback_missing_test")
            .join("definitely-missing.wav");

        let error = load(&path, 8_000, true, 0.0, 0.0).unwrap_err();
        match error {
            SonaraError::AudioFile(message) => {
                #[cfg(feature = "native-wav")]
                {
                    assert!(
                        message.contains("WAV decode failed with native WAV reader"),
                        "{message}"
                    );
                    assert!(
                        message.contains("Symphonia 0.6 fallback failed"),
                        "{message}"
                    );
                }
                #[cfg(not(feature = "native-wav"))]
                assert!(message.contains("definitely-missing.wav"), "{message}");
            }
            other => panic!("expected combined WAV I/O error, got {other:?}"),
        }
    }

    #[test]
    fn test_load_with_tags_flac() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.flac"
        ));
        let (y, _sr, tags) = load_with_tags(path, 22050, true, 0.0, 0.0, true).unwrap();
        assert!(!y.is_empty());
        let t = tags.expect("tags requested → Some");
        assert_eq!(t.title.as_deref(), Some("Test Title"));
        assert_eq!(t.artist.as_deref(), Some("Test Artist"));
        assert_eq!(t.album.as_deref(), Some("Test Album"));
        assert_eq!(t.genre.as_deref(), Some("Electronic"));
        assert_eq!(t.year, Some(2024));
        // Vorbis ORIGINALDATE=1969 → original_year; year stays the file date.
        assert_eq!(t.original_year, Some(1969));
        assert_eq!(t.track_no, Some(3));
    }

    #[test]
    fn test_load_with_tags_mp3_id3() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.mp3"
        ));
        let (y, _sr, tags) = load_with_tags(path, 22050, true, 0.0, 0.0, true).unwrap();
        assert!(!y.is_empty());
        let t = tags.expect("tags requested → Some");
        assert_eq!(t.title.as_deref(), Some("Test Title"));
        assert_eq!(t.artist.as_deref(), Some("Test Artist"));
        assert_eq!(t.album.as_deref(), Some("Test Album"));
        assert_eq!(t.genre.as_deref(), Some("Electronic"));
        assert_eq!(t.year, Some(2024));
        // ID3v2.3 TORY=1969 (StandardTagKey::OriginalDate) → original_year;
        // year comes from TYER=2024 (the semantic split).
        assert_eq!(t.original_year, Some(1969));
        assert_eq!(t.track_no, Some(3));
    }

    #[test]
    fn test_load_with_tags_prefers_newer_id3v2_over_trailing_id3v1() {
        let fixture = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.mp3"
        ));
        let mut bytes = std::fs::read(fixture).unwrap();

        fn set_id3v1_field(tag: &mut [u8; 128], start: usize, len: usize, value: &[u8]) {
            assert!(value.len() <= len);
            tag[start..start + value.len()].copy_from_slice(value);
        }

        let mut id3v1 = [0_u8; 128];
        id3v1[..3].copy_from_slice(b"TAG");
        set_id3v1_field(&mut id3v1, 3, 30, b"Legacy Title");
        set_id3v1_field(&mut id3v1, 33, 30, b"Legacy Artist");
        set_id3v1_field(&mut id3v1, 63, 30, b"Legacy Album");
        set_id3v1_field(&mut id3v1, 93, 4, b"1999");
        bytes.extend_from_slice(&id3v1);

        let dir = std::env::temp_dir().join("sonara_metadata_revision_precedence_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("conflicting-id3.mp3");
        std::fs::write(&path, bytes).unwrap();

        let (_y, _sr, tags) = load_with_tags(&path, 22_050, true, 0.0, 0.0, true).unwrap();
        let tags = tags.expect("tags requested");
        assert_eq!(tags.title.as_deref(), Some("Test Title"));
        assert_eq!(tags.artist.as_deref(), Some("Test Artist"));
        assert_eq!(tags.album.as_deref(), Some("Test Album"));
        assert_eq!(tags.year, Some(2024));
    }

    #[test]
    fn test_load_skips_stacked_id3v2_tags_with_utf16_text() {
        let fixture = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.mp3"
        ));
        let original = std::fs::read(fixture).unwrap();

        // An extra ID3v2.3 tag in front of the fixture's own, as some taggers leave. Its
        // UTF-16 text starts every character with the BOM `FF FE`, which is also an MPEG
        // Layer I sync word: a probe that does not skip the tag syncs on it.
        let mut value = Vec::new();
        for _ in 0..2_000 {
            value.extend_from_slice(&[0xFF, 0xFE, b'T', 0x00]);
        }
        let mut frame_body = vec![0x01, 0xFF, 0xFE, b'D', 0x00, 0x00, 0x00];
        frame_body.extend_from_slice(&value);
        let mut frames = b"TXXX".to_vec();
        frames.extend_from_slice(&(frame_body.len() as u32).to_be_bytes());
        frames.extend_from_slice(&[0, 0]);
        frames.extend_from_slice(&frame_body);
        let size = frames.len() as u32;
        let mut bytes = b"ID3\x03\x00\x00".to_vec();
        bytes.extend((0..4).rev().map(|i| ((size >> (7 * i)) & 0x7F) as u8));
        bytes.extend_from_slice(&frames);
        bytes.extend_from_slice(&original);

        let dir = std::env::temp_dir().join("sonara_stacked_id3v2_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stacked-id3v2.mp3");
        std::fs::write(&path, bytes).unwrap();

        let (expected, expected_sr) = load(fixture, 22_050, true, 0.0, 0.0).unwrap();
        let (y, sr) = load(&path, 22_050, true, 0.0, 0.0).unwrap();
        assert_eq!(sr, expected_sr);
        assert_eq!(y, expected);
    }

    // Fixtures for decode-recovery tests (both fully synthetic):
    // - corrupt.mp3: 3 s 440 Hz tone (64 kbps mono CBR, no Xing header) with
    //   600 bytes zeroed at the 40% offset — several mid-stream frames
    //   damaged (recoverable; sync resumes after the hole).
    // - allbad.mp3: 40 hand-built MPEG1 Layer III frames whose side info
    //   claims part2_3_length=4095 bits with main_data_begin=0 — every
    //   packet raises a DecodeError ("huffman decode overrun"), so nothing
    //   decodes and the guardrail must surface the first decode error.

    #[test]
    fn test_load_recovers_from_damaged_packets() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/corrupt.mp3"
        ));
        let (y, sr) = load(path, 22050, true, 0.0, 0.0).unwrap();
        assert_eq!(sr, 22050);
        // 3 s tone minus the corrupted hole (~0.1 s) and decoder priming;
        // recovery must yield the overwhelming majority of the audio.
        let secs = y.len() as f64 / sr as f64;
        assert!(
            (2.5..=3.2).contains(&secs),
            "expected ~3s recovered, got {secs:.2}s"
        );
        assert!(y.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn test_load_all_packets_damaged_still_errors() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/allbad.mp3"
        ));
        let res = load(path, 22050, true, 0.0, 0.0);
        match res {
            Err(SonaraError::Decode(msg)) => {
                assert!(msg.contains("allbad.mp3"), "path missing in: {msg}");
                assert!(msg.contains("stage=decode"), "stage missing in: {msg}");
            }
            other => panic!("all-packets-damaged file must fail with Decode: {other:?}"),
        }
    }

    #[test]
    fn test_load_fake_mp3_still_errors() {
        let dir = std::env::temp_dir().join("sonara_fake_mp3_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("not_audio.mp3");
        std::fs::write(&path, "this is not an mp3 file\n".repeat(200)).unwrap();
        let res = load(&path, 22050, true, 0.0, 0.0);
        assert!(
            matches!(
                res,
                Err(SonaraError::UnsupportedFormat(_)) | Err(SonaraError::Decode(_))
            ),
            "fake mp3 must still fail: {res:?}"
        );
    }

    #[test]
    fn test_load_mp3_skips_malformed_id3_text_frame() {
        let fixture = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.mp3"
        ));
        let mut bytes = std::fs::read(fixture).unwrap();

        // The synthetic fixture starts with an ID3v2.3 TIT2 frame. Encoding
        // values 0..=3 are defined. Symphonia 0.6 skips the malformed TIT2
        // value while preserving the remaining valid ID3 fields.
        assert_eq!(&bytes[..14], b"ID3\x03\0\0\0\0\x01,TIT2");
        bytes[20] = 4;

        let dir = std::env::temp_dir().join("sonara_malformed_id3_mp3_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("malformed-text-frame.mp3");
        std::fs::write(&path, bytes).unwrap();

        let (y, sr, tags) = load_with_tags(&path, 22050, true, 0.0, 0.0, true).unwrap();
        assert_eq!(sr, 22050);
        assert!(!y.is_empty());
        assert!(y.iter().all(|s| s.is_finite()));
        let tags = tags.expect("tags requested");
        assert_eq!(tags.title, None);
        assert_eq!(tags.artist.as_deref(), Some("Test Artist"));
        assert_eq!(tags.album.as_deref(), Some("Test Album"));
        assert_eq!(tags.genre.as_deref(), Some("Electronic"));
        assert_eq!(tags.year, Some(2024));
        assert_eq!(tags.original_year, Some(1969));
        assert_eq!(tags.track_no, Some(3));
    }

    #[test]
    fn test_load_mp3_retries_after_false_adts_probe() {
        let fixture = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.mp3"
        ));
        let source = std::fs::read(fixture).unwrap();

        // Strip the fixture's 310-byte ID3 tag and prepend the minimum ADTS
        // header that selects reserved sample-rate index 13. Generic probing
        // commits to ADTS and errors; the following bytes are valid synthetic
        // MP3 frames.
        let mut bytes = vec![0xff, 0xf1, 0x7b, 0x7e, 0x2e, 0x58, 0xe2];
        bytes.extend_from_slice(&source[310..]);

        let dir = std::env::temp_dir().join("sonara_false_adts_mp3_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("false-adts-marker.mp3");
        std::fs::write(&path, bytes).unwrap();

        let (y, sr) = load(&path, 22050, true, 0.0, 0.0).unwrap();
        assert_eq!(sr, 22050);
        assert!(!y.is_empty());
        assert!(y.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn test_probe_without_metadata_skips_trailing_id3v1() {
        use symphonia::core::formats::probe::Hint;
        use symphonia::core::io::MediaSourceStream;

        let fixture = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.mp3"
        ));
        let mut bytes = std::fs::read(fixture).unwrap();
        let mut id3v1 = [0_u8; 128];
        let trailing_title = b"Trailing Title";
        id3v1[..3].copy_from_slice(b"TAG");
        id3v1[3..3 + trailing_title.len()].copy_from_slice(trailing_title);
        bytes.extend_from_slice(&id3v1);
        let path = std::env::temp_dir().join("sonara_no_metadata_trailing_id3v1.mp3");
        std::fs::write(&path, bytes).unwrap();

        let file = std::fs::File::open(&path).unwrap();
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        hint.with_extension("mp3");

        let mut format = probe_symphonia_without_metadata(&hint, mss).unwrap();
        let mut metadata = format.metadata();
        let mut tag_values = Vec::new();
        while let Some(revision) = metadata.current() {
            tag_values.extend(
                revision
                    .media
                    .tags
                    .iter()
                    .map(|tag| tag.raw.value.to_string()),
            );
            if metadata.pop().is_none() {
                break;
            }
        }
        assert!(
            !tag_values.iter().any(|value| value == "Trailing Title"),
            "the no-metadata probe must not read a trailing ID3v1 revision"
        );
        drop(format);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_load_without_tags_is_none() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.flac"
        ));
        let (_y, _sr, tags) = load_with_tags(path, 22050, true, 0.0, 0.0, false).unwrap();
        assert!(tags.is_none(), "want_tags=false must not read tags");
    }

    fn build_wav(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = b"WAVE".to_vec();
        for (id, payload) in chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn build_fmt_basic(
        format_tag: u16,
        channels: u16,
        sample_rate: u32,
        avg_bytes_per_sec: u32,
        block_align: u16,
        bits_per_sample: u16,
    ) -> Vec<u8> {
        let mut fmt = Vec::with_capacity(16);
        fmt.extend_from_slice(&format_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&avg_bytes_per_sec.to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits_per_sample.to_le_bytes());
        fmt
    }

    #[cfg(feature = "native-wav")]
    fn build_fmt_extensible(
        channels: u16,
        sample_rate: u32,
        block_align: u16,
        container_bits: u16,
        valid_bits: u16,
        subformat: [u8; 16],
    ) -> Vec<u8> {
        let mut fmt = build_fmt_basic(
            0xFFFE,
            channels,
            sample_rate,
            sample_rate * u32::from(block_align),
            block_align,
            container_bits,
        );
        fmt.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        fmt.extend_from_slice(&valid_bits.to_le_bytes());
        fmt.extend_from_slice(&0u32.to_le_bytes()); // dwChannelMask
        fmt.extend_from_slice(&subformat);
        fmt
    }

    fn write_temp_file(name: &str, ext: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("sonara_native_wav_tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{}-{name}.{ext}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[cfg(feature = "native-wav")]
    fn write_temp_wav(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        write_temp_file(name, "wav", bytes)
    }

    #[cfg(feature = "native-wav")]
    #[test]
    fn test_native_wav_all_sample_formats_bit_exact() {
        // 8-bit unsigned PCM
        {
            let fmt = build_fmt_basic(0x0001, 1, 8_000, 8_000, 1, 8);
            let data = [0u8, 64, 128, 255];
            let path = write_temp_wav("pcm8", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));
            let (decoded, sr) = load_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((sr, decoded.n_channels()), (8_000, 1));
            assert_eq!(
                decoded.plane(0),
                &[-128.0 / 128.0, -64.0 / 128.0, 0.0, 127.0 / 128.0]
            );
        }

        // 16-bit signed PCM (stereo)
        {
            let fmt = build_fmt_basic(0x0001, 2, 44_100, 176_400, 4, 16);
            let raw_samples: [i16; 4] = [-32768, 0, 16384, 32767];
            let data: Vec<u8> = raw_samples
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let path = write_temp_wav("pcm16", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));
            let (decoded, sr) = load_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((sr, decoded.n_channels()), (44_100, 2));
            let scale = 1.0 / 32768.0 as Float;
            assert_eq!(
                decoded.plane(0),
                &[-32768.0 * scale, 16384.0 * scale]
            );
            assert_eq!(decoded.plane(1), &[0.0 * scale, 32767.0 * scale]);
        }

        // 24-bit signed PCM (3 bytes/sample)
        {
            let fmt = build_fmt_basic(0x0001, 1, 48_000, 144_000, 3, 24);
            let vals: [i32; 4] = [-8_388_608, -1, 0, 8_388_607];
            let data: Vec<u8> = vals
                .iter()
                .flat_map(|v| {
                    let b = v.to_le_bytes();
                    [b[0], b[1], b[2]]
                })
                .collect();
            let path = write_temp_wav("pcm24", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));
            let (decoded, sr) = load_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((sr, decoded.n_channels()), (48_000, 1));
            let scale = 1.0 / (1u64 << 23) as Float;
            let expected: Vec<Float> = vals.iter().map(|&v| v as Float * scale).collect();
            assert_eq!(decoded.plane(0), expected.as_slice());
        }

        // 24-in-32 WAVE_FORMAT_EXTENSIBLE (4 bytes/sample, valid_bits = 24, non-zero junk in top byte)
        {
            let fmt = build_fmt_extensible(1, 48_000, 4, 32, 24, KSDATAFORMAT_SUBTYPE_PCM);
            let vals: [i32; 3] = [-8_388_608, 0, 8_388_607];
            let data: Vec<u8> = vals
                .iter()
                .enumerate()
                .flat_map(|(i, v)| {
                    let mut b = v.to_le_bytes();
                    // Top byte carries unrelated bits that must be ignored when valid_bits = 24.
                    b[3] = [0x55, 0xAA, 0x7F][i];
                    b
                })
                .collect();
            let path = write_temp_wav("pcm24in32", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));
            let (decoded, sr) = load_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((sr, decoded.n_channels()), (48_000, 1));
            let scale = 1.0 / (1u64 << 23) as Float;
            let expected: Vec<Float> = vals.iter().map(|&v| v as Float * scale).collect();
            assert_eq!(decoded.plane(0), expected.as_slice());
        }

        // 32-bit signed PCM
        {
            let fmt = build_fmt_basic(0x0001, 1, 44_100, 176_400, 4, 32);
            let vals: [i32; 3] = [i32::MIN, 0, i32::MAX];
            let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let path = write_temp_wav("pcm32", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));
            let (decoded, sr) = load_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((sr, decoded.n_channels()), (44_100, 1));
            let scale = 1.0 / (1u64 << 31) as Float;
            let expected: Vec<Float> = vals.iter().map(|&v| v as Float * scale).collect();
            assert_eq!(decoded.plane(0), expected.as_slice());
        }

        // 32-bit IEEE float
        {
            let fmt = build_fmt_basic(0x0003, 1, 48_000, 192_000, 4, 32);
            let vals: [f32; 3] = [-0.75, 0.0, 0.25];
            let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let path = write_temp_wav("f32", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));
            let (decoded, sr) = load_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((sr, decoded.n_channels()), (48_000, 1));
            assert_eq!(decoded.plane(0), &vals);
        }

        // 64-bit IEEE float
        {
            let fmt = build_fmt_basic(0x0003, 1, 96_000, 768_000, 8, 64);
            let vals: [f64; 3] = [-0.5, 0.125, 0.875];
            let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let path = write_temp_wav("f64", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));
            let (decoded, sr) = load_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((sr, decoded.n_channels()), (96_000, 1));
            let expected: Vec<Float> = vals.iter().map(|&v| v as Float).collect();
            assert_eq!(decoded.plane(0), expected.as_slice());
        }
    }

    #[cfg(feature = "native-wav")]
    #[test]
    fn test_native_wav_quirky_valid_headers() {
        // Odd-length JUNK chunk (3 bytes + pad), fact chunk > 4 bytes (12 bytes),
        // and inaccurate n_bytes_per_sec (999 instead of 16000).
        let fmt = build_fmt_basic(0x0001, 1, 8_000, 999, 2, 16);
        let data = 0x1234_i16.to_le_bytes();
        let wav = build_wav(&[
            (b"JUNK", &[1, 2, 3]),
            (b"fmt ", &fmt),
            (b"fact", &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]),
            (b"data", &data),
        ]);
        let path = write_temp_wav("quirky", &wav);
        let (decoded, sr) = load_wav(&path).unwrap();
        let dur = get_duration(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((sr, decoded.n_channels()), (8_000, 1));
        assert_eq!(decoded.plane(0), &[0x1234_i32 as Float / 32768.0]);
        assert_eq!(dur, 1.0 / 8_000.0);
    }

    #[cfg(feature = "native-wav")]
    #[test]
    fn test_native_wav_rejects_invalid_valid_bits_per_sample_without_panic() {
        // Q-209 #3: valid_bits_per_sample = 65 on a 4-byte container must return
        // Decode without shifting by >= 64.
        let fmt = build_fmt_extensible(1, 44_100, 4, 32, 65, KSDATAFORMAT_SUBTYPE_PCM);
        let data = 0i32.to_le_bytes();
        let path = write_temp_wav(
            "bad-valid-bits",
            &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]),
        );
        let err = load_wav(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(
            matches!(err, SonaraError::Decode(_)),
            "expected Decode for invalid valid_bits_per_sample, got {err:?}"
        );
    }

    #[cfg(feature = "native-wav")]
    #[test]
    fn test_native_wav_truncated_falls_back_to_symphonia_and_agrees_with_get_duration() {
        // Header claims 1000 frames (2000 bytes), file holds only 100 frames (200 bytes).
        // Both native WAV reader and Symphonia 0.6 reject truncated PCM, so `load`,
        // `get_duration`, and `get_samplerate` must all agree on `SonaraError::Decode`
        // (Q-008 #2) rather than trusting the header or misclassifying as `AudioFile`.
        let fmt = build_fmt_basic(0x0001, 1, 8_000, 16_000, 2, 16);
        let full_data = vec![0u8; 2000];
        let mut wav = build_wav(&[(b"fmt ", &fmt), (b"data", &full_data)]);
        wav.truncate(wav.len() - 1800);

        let path = write_temp_wav("truncated", &wav);
        let native_err = load_wav(&path).unwrap_err();
        assert!(
            matches!(native_err, SonaraError::Decode(_)),
            "native reader must reject truncated WAV data, got {native_err:?}"
        );

        let load_err = load(&path, 0, true, 0.0, 0.0).unwrap_err();
        let dur_err = get_duration(&path).unwrap_err();
        let rate_err = get_samplerate(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();

        for (label, err) in [
            ("load", load_err),
            ("get_duration", dur_err),
            ("get_samplerate", rate_err),
        ] {
            match err {
                SonaraError::Decode(msg) => {
                    assert!(
                        msg.contains("WAV decode failed with native WAV reader"),
                        "{label}: {msg}"
                    );
                    assert!(
                        msg.contains("Symphonia 0.6 fallback failed"),
                        "{label}: {msg}"
                    );
                }
                other => panic!("{label} must fail with Decode on truncated WAV, got {other:?}"),
            }
        }
    }

    #[cfg(feature = "native-wav")]
    #[test]
    fn test_native_wav_compressed_adpcm_returns_unsupported_and_falls_back() {
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/fallback-adpcm-ima.wav"
        ));
        let err = load_wav(path).unwrap_err();
        assert!(
            matches!(err, SonaraError::UnsupportedFormat(_)),
            "native reader must report UnsupportedFormat for ADPCM, got {err:?}"
        );
        let (y, sr, tags) = load_with_tags(path, 8_000, true, 0.0, 0.0, true).unwrap();
        assert_eq!(sr, 8_000);
        assert_eq!(tags, None);
        assert!(!y.is_empty());
        assert!(y.iter().all(|s| s.is_finite()));
    }

    #[cfg(feature = "native-wav")]
    #[test]
    fn test_wav_decoder_env_choice_and_symphonia_parity() {
        use std::ffi::OsStr;

        assert!(parse_wav_decoder_choice(None));
        assert!(parse_wav_decoder_choice(Some(OsStr::new(""))));
        assert!(parse_wav_decoder_choice(Some(OsStr::new("native"))));
        assert!(!parse_wav_decoder_choice(Some(OsStr::new("symphonia"))));
        assert!(!parse_wav_decoder_choice(Some(OsStr::new("SYMPHONIA"))));

        // Native WAV reader and Symphonia 0.6 must produce bit-identical PCM on standard 16-bit WAV.
        let fmt = build_fmt_basic(0x0001, 2, 44_100, 176_400, 4, 16);
        let raw_samples: [i16; 8] = [-32768, -16384, -1, 0, 1, 16384, 32767, 12345];
        let data: Vec<u8> = raw_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let path = write_temp_wav("parity16", &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]));

        let (native_ch, native_sr) = load_wav(&path).unwrap();
        let (symp_ch, symp_sr, symp_tags) = load_symphonia(&path, false).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(native_sr, symp_sr);
        assert_eq!(native_ch, symp_ch);
        assert!(symp_tags.is_none());
    }

    #[test]
    fn test_decoded_channels_into_mono_matches_to_mono_bit_for_bit() {
        use ndarray::Array2;

        for n_ch in [1usize, 2, 3, 6, 8] {
            let n_frames = 257;
            let mut mat = Array2::<Float>::zeros((n_ch, n_frames));
            let mut planes = Vec::with_capacity(n_ch);
            for c in 0..n_ch {
                let mut plane = Vec::with_capacity(n_frames);
                for i in 0..n_frames {
                    let v: Float = if i == 0 {
                        -0.0
                    } else if i == 1 && c == 0 {
                        1e-7
                    } else {
                        let phase = (i as Float) * 0.137 * (c + 1) as Float;
                        (phase.sin() * 0.75) + ((c as Float + 1.0) * 1e-4 * phase.cos())
                    };
                    mat[[c, i]] = v;
                    plane.push(v);
                }
                planes.push(plane);
            }
            let expected = if n_ch == 1 {
                // Single-channel `into_mono` is an O(1) move (matching pre-Stage-2
                // `downmix_interleaved`), preserving every sample bit verbatim.
                Array1::from_vec(planes[0].clone())
            } else {
                crate::core::audio::to_mono(mat.view())
            };
            let got = DecodedChannels::from_planes(planes).into_mono();
            assert_eq!(got.len(), expected.len(), "n_ch={n_ch}");
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "n_ch={n_ch} frame={i}: got={g} ({:#x}) vs expected={e} ({:#x})",
                    g.to_bits(),
                    e.to_bits()
                );
            }
        }
    }

    #[test]
    fn test_load_with_tags_offset_duration_windowing() {
        let sr = 1_000u32;
        let n_frames = 1_000usize;

        for (label, n_ch) in [("mono", 1usize), ("stereo", 2usize)] {
            let fmt = build_fmt_basic(
                0x0001,
                n_ch as u16,
                sr,
                sr * (n_ch as u32) * 2,
                (n_ch * 2) as u16,
                16,
            );
            let mut data = Vec::with_capacity(n_frames * n_ch * 2);
            let mut ref_planes = vec![Vec::with_capacity(n_frames); n_ch];
            for i in 0..n_frames {
                for (c, plane) in ref_planes.iter_mut().enumerate() {
                    let raw = if c == 0 {
                        (i as i16).wrapping_mul(17).wrapping_sub(8000)
                    } else {
                        -(i as i16).wrapping_mul(11).wrapping_add(4000)
                    };
                    data.extend_from_slice(&raw.to_le_bytes());
                    plane.push(raw as Float / 32768.0);
                }
            }
            let path = write_temp_file(
                &format!("window-{label}"),
                "wav",
                &build_wav(&[(b"fmt ", &fmt), (b"data", &data)]),
            );

            let full_mono = DecodedChannels::from_planes(ref_planes.clone()).into_mono();
            let cases = [
                (0.0, 0.0, 0usize, n_frames),
                (0.2, 0.3, 200, 500),
                (0.2, 0.0, 200, n_frames),
                (0.95, 0.5, 950, n_frames),
            ];

            for (offset, duration, start, end) in cases {
                let (y_mono, got_sr, tags) =
                    load_with_tags(&path, 0, true, offset, duration, true).unwrap();
                assert_eq!(got_sr, sr);
                assert!(tags.is_none());
                let want_mono = &full_mono.as_slice().unwrap()[start..end];
                assert_eq!(
                    y_mono.as_slice().unwrap().len(),
                    want_mono.len(),
                    "{label} mono offset={offset} duration={duration}"
                );
                for (i, (&g, &w)) in y_mono.iter().zip(want_mono.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{label} mono offset={offset} duration={duration} sample={i}"
                    );
                }

                // mono=false succeeds on mono files and rejects multi-channel files.
                let res_nomono = load_with_tags(&path, 0, false, offset, duration, false);
                if n_ch == 1 {
                    let (y_ch0, got_sr2, _) = res_nomono.unwrap();
                    assert_eq!(got_sr2, sr);
                    assert_eq!(y_ch0.as_slice().unwrap(), &ref_planes[0][start..end]);
                } else {
                    assert!(
                        matches!(res_nomono, Err(SonaraError::InvalidParameter { param: "mono", .. })),
                        "{label}: expected InvalidParameter for mono=false on multi-channel, got {res_nomono:?}"
                    );
                }
            }

            let past_end = load_with_tags(&path, 0, true, 5.0, 0.5, false);
            assert!(
                matches!(
                    past_end,
                    Err(SonaraError::InvalidParameter {
                        param: "offset",
                        ..
                    })
                ),
                "{label}: expected InvalidParameter for offset > duration, got {past_end:?}"
            );

            std::fs::remove_file(&path).unwrap();
        }
    }

    fn build_aiff_pcm16(channels: u16, samples_interleaved: &[i16]) -> Vec<u8> {
        let n_frames = (samples_interleaved.len() / usize::from(channels)) as u32;
        // COMM chunk: 18 bytes payload (44100 Hz as 80-bit IEEE 754 extended).
        let mut comm = Vec::with_capacity(18);
        comm.extend_from_slice(&channels.to_be_bytes());
        comm.extend_from_slice(&n_frames.to_be_bytes());
        comm.extend_from_slice(&16u16.to_be_bytes());
        comm.extend_from_slice(&[0x40, 0x0E, 0xAC, 0x44, 0, 0, 0, 0, 0, 0]);

        // SSND chunk: 8-byte header (offset=0, blockSize=0) + big-endian i16 data.
        let mut ssnd = Vec::with_capacity(8 + samples_interleaved.len() * 2);
        ssnd.extend_from_slice(&0u32.to_be_bytes());
        ssnd.extend_from_slice(&0u32.to_be_bytes());
        for &s in samples_interleaved {
            ssnd.extend_from_slice(&s.to_be_bytes());
        }

        let mut body = b"AIFF".to_vec();
        body.extend_from_slice(b"COMM");
        body.extend_from_slice(&(comm.len() as u32).to_be_bytes());
        body.extend_from_slice(&comm);
        body.extend_from_slice(b"SSND");
        body.extend_from_slice(&(ssnd.len() as u32).to_be_bytes());
        body.extend_from_slice(&ssnd);

        let mut out = b"FORM".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Reference Symphonia decoder using `copy_to_vec_interleaved` to verify
    /// that planar `copy_to_slice_planar` decoding is bit-for-bit identical.
    fn symphonia_reference_interleaved(path: &Path) -> (Vec<Float>, usize, u32) {
        use symphonia::core::codecs::audio::AudioDecoderOptions;
        use symphonia::core::errors::Error as SymphoniaError;
        use symphonia::core::formats::probe::Hint;
        use symphonia::core::formats::{FormatOptions, TrackType};
        use symphonia::core::io::MediaSourceStream;
        use symphonia::core::meta::MetadataOptions;

        let file = std::fs::File::open(path).unwrap();
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let mut format = symphonia::default::get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .unwrap();
        let track = format.default_track(TrackType::Audio).unwrap();
        let track_id = track.id;
        let codec_params = track.codec_params.as_ref().unwrap().audio().unwrap().clone();
        let sr = codec_params.sample_rate.unwrap();
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
            .unwrap();

        let mut interleaved = Vec::<Float>::new();
        let mut n_channels = 0usize;
        while let Some(packet) = format.next_packet().unwrap() {
            if packet.track_id != track_id {
                continue;
            }
            match decoder.decode(&packet) {
                Ok(decoded) => {
                    if n_channels == 0 {
                        n_channels = decoded.spec().channels().count();
                    }
                    let mut buf = Vec::<Float>::new();
                    decoded.copy_to_vec_interleaved(&mut buf);
                    interleaved.extend_from_slice(&buf);
                }
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(e) => panic!("unexpected decode error on {}: {e}", path.display()),
            }
        }
        (interleaved, n_channels, sr)
    }

    #[test]
    fn test_symphonia_planar_matches_interleaved_reference() {
        let aiff_samples: [i16; 16] = [
            -32768, 32767, -16384, 16384, -1, 1, 0, -12345, 23456, -777, 888, 999, -4096, 4096,
            100, -100,
        ];
        let aiff_path = write_temp_file("planar-ref", "aiff", &build_aiff_pcm16(2, &aiff_samples));

        let fixtures: Vec<(&str, std::path::PathBuf)> = vec![
            (
                "flac",
                Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../tests/fixtures/tagged.flac"
                ))
                .to_path_buf(),
            ),
            (
                "mp3",
                Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../tests/fixtures/tagged.mp3"
                ))
                .to_path_buf(),
            ),
            ("aiff", aiff_path.clone()),
            (
                "adpcm-wav",
                Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../tests/fixtures/fallback-adpcm-ima.wav"
                ))
                .to_path_buf(),
            ),
        ];

        for (label, path) in &fixtures {
            let (ref_inter, ref_ch, ref_sr) = symphonia_reference_interleaved(path);
            let (got, got_sr, got_tags) = load_symphonia(path, false).unwrap();
            assert_eq!(got_sr, ref_sr, "{label} sample rate");
            assert_eq!(got.n_channels(), ref_ch, "{label} channels");
            assert!(got_tags.is_none());
            let n_frames = ref_inter.len() / ref_ch;
            assert_eq!(got.n_frames(), n_frames, "{label} frames");
            for c in 0..ref_ch {
                let plane = got.plane(c);
                for f in 0..n_frames {
                    let expected = ref_inter[f * ref_ch + c];
                    assert_eq!(
                        plane[f].to_bits(),
                        expected.to_bits(),
                        "{label} ch={c} frame={f}: got={} vs expected={expected}",
                        plane[f]
                    );
                }
            }
        }

        std::fs::remove_file(&aiff_path).unwrap();
    }

    #[test]
    fn test_get_duration_and_samplerate_agree_with_load_across_formats() {
        // 1. Standard 16-bit stereo WAV
        let wav_fmt = build_fmt_basic(0x0001, 2, 44_100, 176_400, 4, 16);
        let wav_data = vec![0u8; 441 * 4]; // 0.01 s
        let wav_path = write_temp_file(
            "info-wav",
            "wav",
            &build_wav(&[(b"fmt ", &wav_fmt), (b"data", &wav_data)]),
        );

        // 2. Truncated WAV (header claims 1000 frames, file has 100 frames)
        let trunc_fmt = build_fmt_basic(0x0001, 1, 8_000, 16_000, 2, 16);
        let mut trunc_bytes = build_wav(&[(b"fmt ", &trunc_fmt), (b"data", &vec![0u8; 2000])]);
        trunc_bytes.truncate(trunc_bytes.len() - 1800);
        let trunc_path = write_temp_file("info-trunc", "wav", &trunc_bytes);

        // 3. Stereo 16-bit AIFF
        let aiff_samples = vec![1234i16; 400]; // 200 stereo frames at 44100 Hz
        let aiff_path = write_temp_file("info-aiff", "aiff", &build_aiff_pcm16(2, &aiff_samples));

        let valid_cases: Vec<(&str, std::path::PathBuf)> = vec![
            ("wav", wav_path.clone()),
            (
                "adpcm-wav",
                Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../tests/fixtures/fallback-adpcm-ima.wav"
                ))
                .to_path_buf(),
            ),
            (
                "flac",
                Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../tests/fixtures/tagged.flac"
                ))
                .to_path_buf(),
            ),
            (
                "mp3",
                Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../tests/fixtures/tagged.mp3"
                ))
                .to_path_buf(),
            ),
            ("aiff", aiff_path.clone()),
            (
                "corrupt-mp3",
                Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../tests/fixtures/corrupt.mp3"
                ))
                .to_path_buf(),
            ),
        ];

        for (label, path) in &valid_cases {
            let (y, sr) = load(path, 0, true, 0.0, 0.0).unwrap();
            let got_dur = get_duration(path).unwrap();
            let got_sr = get_samplerate(path).unwrap();
            assert_eq!(got_sr, sr, "{label}: samplerate mismatch");
            assert_eq!(
                got_dur.to_bits(),
                (y.len() as Float / sr as Float).to_bits(),
                "{label}: duration mismatch"
            );
        }

        // Error agreement on truncated WAV and all-damaged MP3.
        let allbad_path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/allbad.mp3"
        ));
        for (label, path) in [("truncated-wav", trunc_path.as_path()), ("allbad-mp3", allbad_path)] {
            assert!(
                load(path, 0, true, 0.0, 0.0).is_err(),
                "{label}: load must fail"
            );
            assert!(
                get_duration(path).is_err(),
                "{label}: get_duration must fail"
            );
            assert!(
                get_samplerate(path).is_err(),
                "{label}: get_samplerate must fail"
            );
        }

        std::fs::remove_file(&wav_path).unwrap();
        std::fs::remove_file(&trunc_path).unwrap();
        std::fs::remove_file(&aiff_path).unwrap();
    }

    #[test]
    fn test_parallel_flac_matches_sequential_bit_for_bit() {
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.flac"
        ));
        let (seq, seq_sr, seq_tags) = load_symphonia_inner(path, true, false, 1).unwrap();
        let (par1, par1_sr, par1_tags) = load_symphonia_inner(path, true, true, 1).unwrap();
        let (par8, par8_sr, par8_tags) =
            load_symphonia_inner(path, true, true, FLAC_PAR_CHUNK_PACKETS).unwrap();

        assert_eq!(seq_sr, par1_sr);
        assert_eq!(seq_sr, par8_sr);
        assert_eq!(seq_tags, par1_tags);
        assert_eq!(seq_tags, par8_tags);
        assert_eq!(seq.n_channels(), par1.n_channels());
        assert_eq!(seq.n_frames(), par1.n_frames());
        assert_eq!(seq.n_channels(), par8.n_channels());
        assert_eq!(seq.n_frames(), par8.n_frames());
        for c in 0..seq.n_channels() {
            let a = seq.plane(c);
            let b = par1.plane(c);
            let d = par8.plane(c);
            for i in 0..a.len() {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "par1 ch={c} frame={i}");
                assert_eq!(a[i].to_bits(), d[i].to_bits(), "par8 ch={c} frame={i}");
            }
        }
    }
}
