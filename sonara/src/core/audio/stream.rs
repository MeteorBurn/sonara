//! Block-wise reading of a file, with a stateful resampler for chunks.

use std::path::Path;

use ndarray::ArrayView1;

use super::decode::load;
use super::resample::rubato_resampler;
use crate::error::{Result, SonaraError};
use crate::types::{AudioBuffer, Float};

/// Samples from the start of one block to the start of the next.
fn block_step(block_length: usize, hop_length: usize) -> Result<usize> {
    match block_length.saturating_mul(hop_length) {
        0 => Err(SonaraError::InvalidParameter {
            param: if hop_length == 0 { "hop_length" } else { "block_length" },
            reason: "must be > 0".into(),
        }),
        step => Ok(step),
    }
}

/// Stream audio from a file in fixed-length blocks.
///
/// Returns a Vec of audio blocks. Each block is an AudioBuffer of `block_length` samples.
/// For true streaming, the caller should process blocks as they arrive.
pub fn stream(
    path: &Path,
    block_length: usize,
    frame_length: usize,
    hop_length: usize,
    sr: u32,
    mono: bool,
) -> Result<Vec<AudioBuffer>> {
    let (y, _) = load(path, sr, mono, 0.0, 0.0)?;
    stream_from_signal(y.view(), block_length, frame_length, hop_length)
}

/// Stateful stream resampler for chunk-by-chunk processing.
///
/// Wraps rubato's FFT resampler with internal buffering so that input
/// chunks of arbitrary size can be processed incrementally.
pub struct StreamResampler {
    resampler: rubato::Fft<f32>,
    buffer: Vec<f32>,
    /// Samples taken in and given out since the start of the signal.
    received: usize,
    returned: usize,
    /// Samples of the resampler's delay that are still to be dropped.
    delay: usize,
}

impl StreamResampler {
    /// Create a new stream resampler.
    ///
    /// - `orig_sr` / `target_sr`: source and target sample rates
    /// - `chunk_size`: internal processing chunk size (default 1024)
    pub fn new(orig_sr: u32, target_sr: u32, chunk_size: usize) -> Result<Self> {
        use rubato::Resampler;

        if orig_sr == target_sr {
            return Err(SonaraError::InvalidParameter {
                param: "target_sr",
                reason: "target_sr must differ from orig_sr".into(),
            });
        }

        let resampler = rubato_resampler(orig_sr, target_sr, chunk_size)?;

        Ok(Self {
            delay: resampler.output_delay(),
            resampler,
            buffer: Vec::new(),
            received: 0,
            returned: 0,
        })
    }

    /// Convert every full block in the buffer; the delay at the start is left out.
    fn convert_blocks(&mut self) -> Result<Vec<Float>> {
        use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
        use rubato::Resampler;

        let needed = self.resampler.input_frames_next();
        let mut output = Vec::new();

        while self.buffer.len() >= needed {
            let input_data = vec![self.buffer.drain(..needed).collect::<Vec<_>>()];
            let input = SequentialSliceOfVecs::new(&input_data, 1, needed)
                .map_err(|e| SonaraError::Fft(format!("stream resample input: {e}")))?;

            let out_len = self.resampler.output_frames_next();
            let mut output_data = vec![vec![0.0f32; out_len]];
            let mut out_buf = SequentialSliceOfVecs::new_mut(&mut output_data, 1, out_len)
                .map_err(|e| SonaraError::Fft(format!("stream resample output: {e}")))?;

            let (_n_in, n_out) = self
                .resampler
                .process_into_buffer(&input, &mut out_buf, None)
                .map_err(|e| SonaraError::Fft(format!("stream resample: {e}")))?;

            let late = self.delay.min(n_out);
            self.delay -= late;
            output.extend_from_slice(&output_data[0][late..n_out]);
        }

        self.returned += output.len();
        Ok(output)
    }

    /// Process a chunk of input samples, returning resampled output.
    ///
    /// Internally buffers samples until enough are available for the
    /// resampler's required input size. May return an empty Vec if
    /// not enough samples have been accumulated yet.
    pub fn process_chunk(&mut self, chunk: &[Float]) -> Result<Vec<Float>> {
        self.buffer.extend_from_slice(chunk);
        self.received += chunk.len();
        self.convert_blocks()
    }

    /// Return the rest of the signal.
    ///
    /// Call this after the last chunk. All chunks together then hold the whole signal without a delay:
    /// the samples of `resample`, except when the rate is halved, where that has a filter of its own.
    /// The next chunk starts a new signal.
    pub fn flush(&mut self) -> Result<Vec<Float>> {
        use rubato::Resampler;

        // The length `resample` returns
        let total = (self.resampler.resample_ratio() * self.received as f64).ceil() as usize;
        let mut output = Vec::new();
        while self.returned < total {
            self.buffer.resize(self.resampler.input_frames_next(), 0.0);
            output.extend(self.convert_blocks()?);
        }
        output.truncate(output.len() - (self.returned - total));

        self.resampler.reset();
        self.buffer.clear();
        (self.received, self.returned) = (0, 0);
        self.delay = self.resampler.output_delay();
        Ok(output)
    }
}

/// Stream audio at another sample rate: the blocks of `load` at `target_sr`.
///
/// Like `stream`, it reads and converts the whole file before it cuts the blocks.
pub fn stream_with_resample(
    path: &Path,
    block_length: usize,
    frame_length: usize,
    hop_length: usize,
    target_sr: u32,
    mono: bool,
) -> Result<Vec<AudioBuffer>> {
    if target_sr == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "target_sr",
            reason: "must be > 0".into(),
        });
    }
    stream(
        path,
        block_length,
        frame_length,
        hop_length,
        target_sr,
        mono,
    )
}

/// Helper: chunk a signal into stream blocks.
fn stream_from_signal(
    y: ArrayView1<Float>,
    block_length: usize,
    frame_length: usize,
    hop_length: usize,
) -> Result<Vec<AudioBuffer>> {
    let step = block_step(block_length, hop_length)?;
    let mut blocks = Vec::new();
    let mut pos = 0;
    while pos < y.len() {
        let end = pos.saturating_add(step).saturating_add(frame_length).min(y.len());
        blocks.push(y.slice(ndarray::s![pos..end]).to_owned());
        pos = pos.saturating_add(step);
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::super::resample::resample;
    use super::*;
    use ndarray::Array1;

    /// Chunks of any size give the samples of `resample`, from the first to the last.
    #[test]
    fn chunks_equal_the_signal_converted_at_once() {
        for (from, to) in [(48000, 22050), (44100, 48000), (48000, 44100)] {
            let mut resampler = StreamResampler::new(from, to, 1024).unwrap();
            // The second signal shows that `flush` leaves nothing behind.
            for n in [0, 1, 1000, 1024, 2048, 2049, 50_000] {
                let y = Array1::from_shape_fn(n, |i| (0.05 * i as Float).sin());
                let mut joined = Vec::new();
                for chunk in y.as_slice().unwrap().chunks(700) {
                    joined.extend(resampler.process_chunk(chunk).unwrap());
                }
                joined.extend(resampler.flush().unwrap());
                assert_eq!(
                    joined,
                    resample(y.view(), from, to).unwrap().to_vec(),
                    "{n} samples, {from} to {to}"
                );
            }
        }
    }

    #[test]
    fn a_step_of_zero_is_an_error() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tagged.flac");
        for (block, hop) in [(0, 512), (256, 0)] {
            assert!(stream(&path, block, 2048, hop, 22050, true).is_err());
            assert!(stream_with_resample(&path, block, 2048, hop, 8000, true).is_err());
        }
        assert_eq!(stream(&path, usize::MAX, 2048, 512, 22050, true).unwrap().len(), 1);
    }
}
