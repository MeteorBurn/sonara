//! Audio loading, resampling, and time-domain processing.
//!
//! Audio I/O, resampling, streaming, and time-domain processing.
//! Includes load, stream, to_mono, resample, get_duration, get_samplerate,
//! autocorrelate, lpc, zero_crossings, clicks, tone, chirp, mu_compress, mu_expand.

mod decode;
mod resample;
mod signal;
mod stream;
mod tags;

pub(crate) use self::decode::{decode_interleaved, downmix_interleaved};
pub use self::decode::{get_duration, get_samplerate, load, load_with_tags};
pub(crate) use self::resample::resample_rubato;
pub use self::resample::{resample, to_mono};
pub use self::signal::{
    autocorrelate, chirp, clicks, lpc, mu_compress, mu_expand, tone, zero_crossings,
};
pub use self::stream::{stream, stream_with_resample, StreamResampler};
pub use self::tags::TrackTags;
