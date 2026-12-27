//! Reading an audio file: the WAV fast path, Symphonia for everything else, the downmix,
//! the file's duration and sample rate.

use std::path::Path;

use ndarray::Array1;

use super::resample::resample;
use super::tags::{merge_format_metadata, TrackTags};
use crate::error::{Result, SonaraError};
use crate::types::Float;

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
/// WAV files try hound first, retry through Symphonia 0.6 on failure, and
/// always yield `None`.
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
    let (mut samples, native_sr, n_channels, tags) = decode_interleaved(path, want_tags)?;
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
    let total_samples = samples.len() / n_channels;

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

    // Keep the requested frames.
    samples.truncate(end_sample * n_channels);
    samples.drain(..offset_samples * n_channels);
    let mut audio = downmix_interleaved(samples, n_channels);

    // Resample if needed
    let target_sr = if sr == 0 { native_sr } else { sr };
    if target_sr != native_sr {
        audio = resample(audio.view(), native_sr, target_sr)?;
    }

    Ok((audio, target_sr, tags))
}

/// Downmix interleaved frames inside their own buffer, so no second copy of
/// the file lives next to it. The channel sum starts from zero and runs in
/// channel order, which is what [`to_mono`] computes.
pub(crate) fn downmix_interleaved(mut samples: Vec<Float>, n_channels: usize) -> Array1<Float> {
    if n_channels > 1 {
        let n_samples = samples.len() / n_channels;
        for i in 0..n_samples {
            let sum = samples[i * n_channels..(i + 1) * n_channels]
                .iter()
                .fold(0.0, |acc: Float, &v| acc + v);
            samples[i] = sum / n_channels as Float;
        }
        samples.truncate(n_samples);
    }
    // The array keeps the buffer's whole capacity: give back what is unused.
    samples.shrink_to_fit();
    Array1::from_vec(samples)
}

/// Decode a file to interleaved samples at its native rate:
/// (samples, sample rate, channel count, tags).
pub(crate) fn decode_interleaved(
    path: &Path,
    want_tags: bool,
) -> Result<(Vec<Float>, u32, usize, Option<TrackTags>)> {
    // Try hound first for WAV files (fastest path). WAV carries no tags here.
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("wav") {
        match load_wav(path) {
            Ok((s, r, c)) => Ok((s, r, c, None)),
            Err(hound_err) => match load_symphonia(path, false) {
                Ok((s, r, c, _)) => Ok((s, r, c, None)),
                Err(symphonia_err) => Err(combine_wav_errors(path, hound_err, symphonia_err)),
            },
        }
    } else {
        load_symphonia(path, want_tags)
    }
}

/// Load WAV file using hound (fast path).
fn load_wav(path: &Path) -> Result<(Vec<Float>, u32, usize)> {
    let reader = hound::WavReader::open(path)
        .map_err(|e| SonaraError::AudioFile(format!("{}: {}", path.display(), e)))?;

    let spec = reader.spec();
    let sr = spec.sample_rate;
    let n_channels = spec.channels as usize;

    // Reserve the buffer once: grown by doubling, the old and the new block are
    // alive together. The header's count is capped by what the file can hold.
    let on_disk = std::fs::metadata(path).map_or(0, |m| m.len())
        / u64::from(spec.bits_per_sample.div_ceil(8).max(1));
    let mut samples: Vec<Float> =
        Vec::with_capacity(u64::from(reader.len()).min(on_disk) as usize);
    let decode_error = |e: hound::Error| SonaraError::Decode(e.to_string());
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.into_samples::<f32>() {
                samples.push(s.map_err(decode_error)? as Float);
            }
        }
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            let scale = 1.0 / (1u64 << (bits - 1)) as Float;
            for s in reader.into_samples::<i32>() {
                samples.push(s.map_err(decode_error)? as Float * scale);
            }
        }
    }

    Ok((samples, sr, n_channels))
}

/// Preserve the public error category when both WAV backends fail for the same
/// reason while retaining both diagnostics. In particular, a missing or
/// unreadable file remains an I/O error instead of being reported as corrupt
/// audio merely because the fallback was attempted.
fn combine_wav_errors(
    path: &Path,
    hound_err: SonaraError,
    symphonia_err: SonaraError,
) -> SonaraError {
    let message = format!(
        "{}: WAV decode failed with Hound ({hound_err}); \
         Symphonia 0.6 fallback failed ({symphonia_err})",
        path.display(),
    );
    match (&hound_err, &symphonia_err) {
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

/// Probe enabled container formats without registering Symphonia metadata readers.
///
/// This prevents leading and trailing tag/visual probing when callers did not
/// request tags, while retaining every format reader enabled for SONARA.
fn probe_symphonia_without_metadata<'s>(
    hint: &symphonia::core::formats::probe::Hint,
    mss: symphonia::core::io::MediaSourceStream<'s>,
) -> symphonia::core::errors::Result<Box<dyn symphonia::core::formats::FormatReader + 's>> {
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

/// Load audio file using symphonia (supports mp3, flac, ogg, etc.).
///
/// When `want_tags` is `true`, container/stream metadata tags are also collected
/// (see [`TrackTags`]); when `false`, Symphonia metadata readers are not probed.
fn load_symphonia(
    path: &Path,
    want_tags: bool,
) -> Result<(Vec<Float>, u32, usize, Option<TrackTags>)> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = std::fs::File::open(path)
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
            let file = std::fs::File::open(path)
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

    // In Symphonia 0.6, metadata discovered while probing is queued directly
    // on the format reader. Merge all currently available revisions in order,
    // including track-specific metadata, so the first value per field wins.
    let tags = if want_tags {
        let mut t = TrackTags::default();
        merge_format_metadata(&mut *format, track_id, &mut t);
        Some(t)
    } else {
        None
    };

    let decoder_options = AudioDecoderOptions::default();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&codec_params, &decoder_options)
        .map_err(|e| map_symphonia_err(path, "codec-init", codec_name, e))?;

    // Pre-allocate output with estimated capacity (avoid repeated growth)
    let estimated_samples = estimated_frames
        .map(|f| (f as usize).saturating_mul(n_channels))
        .unwrap_or(sr as usize * 300 * n_channels); // fallback: 5 min
    let mut samples = Vec::new();
    // A damaged header can claim more than memory holds, and `with_capacity` would
    // end the process. Ignore a refusal: the buffer then grows while decoding.
    let _ = samples.try_reserve_exact(estimated_samples);

    // Symphonia 0.6 converts generic decoded buffers directly into an
    // interleaved vector. Reuse the packet vector across the decode loop.
    let mut packet_samples = Vec::<f32>::new();

    // Packet-level decode tolerance: symphonia classifies bitstream-local
    // defects (e.g. mpa "invalid main_data offset" or huffman overruns in
    // MP3s with a damaged bit reservoir) as recoverable `DecodeError` — the
    // decoder remains usable and subsequent packets can decode normally.
    // Such packets are skipped rather than failing the whole file; every
    // other error stays fatal. Guardrails after the loop ensure a stream
    // where nothing decoded still surfaces its decode error.
    let mut skipped_packets: usize = 0;
    let mut first_decode_err: Option<SonaraError> = None;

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
                // The decoder must be rebuilt (e.g. stream parameters changed
                // mid-file); the triggering packet is lost.
                skipped_packets += 1;
                decoder = symphonia::default::get_codecs()
                    .make_audio_decoder(&codec_params, &decoder_options)
                    .map_err(|e| map_symphonia_err(path, "codec-init", codec_name, e))?;
                continue;
            }
            Err(e) => return Err(map_symphonia_err(path, "decode", codec_name, e)),
        };

        decoded.copy_to_vec_interleaved(&mut packet_samples);
        samples.extend_from_slice(&packet_samples);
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
        if samples.is_empty() {
            return Err(first_decode_err.unwrap_or_else(|| {
                ctx(format!("all {skipped_packets} packets failed to decode"))
            }));
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(ctx(format!(
                "non-finite samples after skipping {skipped_packets} damaged packets"
            )));
        }
    }

    Ok((samples, sr, n_channels, tags))
}

/// Frames per channel and native sample rate: from the header of a WAV file that Hound
/// can open, by decoding any other file.
fn frames_and_rate(path: &Path) -> Result<(usize, u32)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("wav") {
        if let Ok(reader) = hound::WavReader::open(path) {
            return Ok((reader.duration() as usize, reader.spec().sample_rate));
        }
    }
    let (samples, sr, n_channels, _) = decode_interleaved(path, false)?;
    Ok((samples.len() / n_channels, sr))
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

    #[test]
    fn test_patched_hound_reads_data_after_odd_length_unknown_chunk() {
        let wav = &b"RIFF\x32\x00\x00\x00WAVE\
JUNK\x03\x00\x00\x00\x01\x02\x03\x00\
fmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00\
data\x02\x00\x00\x00\x34\x12"[..];

        let mut reader = hound::WavReader::new(std::io::Cursor::new(wav)).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 8_000);
        let samples: Vec<i16> = reader.samples().map(|sample| sample.unwrap()).collect();
        assert_eq!(samples, vec![0x1234]);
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
    fn test_wav_falls_back_to_symphonia_when_hound_rejects_codec() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/fallback-adpcm-ima.wav"
        ));

        let hound_error = match hound::WavReader::open(path) {
            Ok(_) => panic!("the fixture must exercise the fallback rather than Hound"),
            Err(error) => error,
        };
        assert!(
            matches!(
                hound_error,
                hound::Error::Unsupported | hound::Error::FormatError(_)
            ),
            "expected a Hound format rejection, got {hound_error:?}"
        );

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
        match error {
            SonaraError::Decode(message) => {
                assert!(
                    message.contains("WAV decode failed with Hound"),
                    "{message}"
                );
                assert!(
                    message.contains("Symphonia 0.6 fallback failed"),
                    "{message}"
                );
            }
            other => panic!("expected combined WAV decode error, got {other:?}"),
        }
    }

    #[test]
    fn test_wav_fallback_preserves_io_error_for_missing_file() {
        let path = std::env::temp_dir()
            .join("sonara_wav_fallback_missing_test")
            .join("definitely-missing.wav");

        let error = load(&path, 8_000, true, 0.0, 0.0).unwrap_err();
        match error {
            SonaraError::AudioFile(message) => {
                assert!(
                    message.contains("WAV decode failed with Hound"),
                    "{message}"
                );
                assert!(
                    message.contains("Symphonia 0.6 fallback failed"),
                    "{message}"
                );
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
}
