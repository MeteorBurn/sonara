//! Side share and left/right correlation on the input's own channels (the `stereo_field` feature).

use ndarray::ArrayView2;

use crate::types::Float;

// ---- Stereo field (Side share and L/R correlation on the file's channels), math in f64 ----

// Width: Tardieu et al., DAFx 2011, eq. (3), sigma(L-R)/sigma(L+R), in the
// bounded form E_S / (E_M + E_S).
// Edge of the low band, Hz: project choice, no published norm. So is its
// filter, a Butterworth low-pass of order 4.
const STEREO_LOW_CUTOFF_HZ: f64 = 150.0;
// Correlation frame, seconds, no overlap, mean over frames: Ziemer 2023 (arXiv:2302.01090).
const STEREO_FRAME_SEC: f64 = 2048.0 / 22050.0;
// Silence threshold, a variance of -70 dB, and "no variance reads 0":
// Essentia FalseStereoDetector / RTW 1260C.
const STEREO_SILENCE_POWER: f64 = 1e-7;
// Low percentile of the frame correlations: project choice, no published norm.
const STEREO_CORRELATION_LOW_QUANTILE: f64 = 0.05;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct StereoField {
    pub(crate) side_ratio: Option<Float>,
    pub(crate) side_ratio_low: Option<Float>,
    pub(crate) correlation_mean: Option<Float>,
    pub(crate) correlation_p05: Option<Float>,
}

/// Running sums over a pair of channels.
#[derive(Clone, Copy, Default)]
struct PairSums {
    n: f64,
    l: f64,
    r: f64,
    ll: f64,
    rr: f64,
    lr: f64,
}

impl PairSums {
    #[inline]
    fn add(&mut self, l: f64, r: f64) {
        self.n += 1.0;
        self.l += l;
        self.r += r;
        self.ll += l * l;
        self.rr += r * r;
        self.lr += l * r;
    }

    /// `(1 - 2 cov(L, R) / (var L + var R)) / 2`, the Side share of the energy
    /// with each channel's mean removed; `None` without samples or when the
    /// mean variance is below the silence threshold.
    fn side_ratio(&self) -> Option<Float> {
        let (mean_l, mean_r) = (self.l / self.n, self.r / self.n);
        let var = (self.ll / self.n - mean_l * mean_l) + (self.rr / self.n - mean_r * mean_r);
        let cov = self.lr / self.n - mean_l * mean_r;
        (var / 2.0 >= STEREO_SILENCE_POWER)
            .then(|| (0.5 * (1.0 - 2.0 * cov / var)).clamp(0.0, 1.0) as Float)
    }

    /// Pearson correlation of the frame; 0 when a channel has no variance,
    /// `None` when the variance of both channels is below the silence
    /// threshold (a constant offset is not signal).
    fn correlation(&self) -> Option<Float> {
        // `n^2` times the variances.
        let var_l = self.n * self.ll - self.l * self.l;
        let var_r = self.n * self.rr - self.r * self.r;
        let floor = STEREO_SILENCE_POWER * self.n * self.n;
        if var_l < floor && var_r < floor {
            return None;
        }
        // A constant channel keeps a rounding residue of about 1e-12 of its
        // power here, so "no variance" is tested against the power, not zero.
        let flat = |var: f64, power: f64| var <= 1e-9 * self.n * power;
        Some(if flat(var_l, self.ll) || flat(var_r, self.rr) {
            0.0
        } else {
            ((self.n * self.lr - self.l * self.r) / (var_l * var_r).sqrt()).clamp(-1.0, 1.0)
                as Float
        })
    }
}

/// Stereo field of the channels (rows) at their sample rate `sr`: the Side
/// share of the energy, whole and below 150 Hz, and the mean and 5th
/// percentile of the per-frame correlation of the unfiltered channels. One
/// channel reads as `L = R`; everything is `None` for no or over two channels.
pub(crate) fn stereo_field(channels: ArrayView2<Float>, sr: u32) -> StereoField {
    let (left, right) = match channels.nrows() {
        1 => (channels.row(0), channels.row(0)),
        2 => (channels.row(0), channels.row(1)),
        _ => return StereoField::default(),
    };
    let interleaved_stereo = if channels.nrows() == 2 && channels.strides() == [1, 2] {
        channels.as_slice_memory_order()
    } else {
        None
    };
    stereo_field_pair(left, right, channels.nrows(), interleaved_stereo, sr)
}

/// [`stereo_field`] over a slice of planar channel views.
pub(crate) fn stereo_field_views(channels: &[ndarray::ArrayView1<'_, Float>], sr: u32) -> StereoField {
    let (left, right) = match channels {
        [only] => (*only, *only),
        [left, right] => (*left, *right),
        _ => return StereoField::default(),
    };
    stereo_field_pair(left, right, channels.len(), None, sr)
}

fn stereo_field_pair(
    left: ndarray::ArrayView1<'_, Float>,
    right: ndarray::ArrayView1<'_, Float>,
    n_channels: usize,
    interleaved_stereo: Option<&[Float]>,
    sr: u32,
) -> StereoField {
    let fs = sr as f64;
    // Each channel's mean comes off before the low-pass: left in, a constant
    // offset would reach the filter as a step and read as bass.
    let n_f = left.len() as f64;
    let (mean_l, mean_r) = if n_channels == 1 {
        let sum = match left.as_slice() {
            Some(s) => s.iter().map(|&v| v as f64).sum::<f64>(),
            None => left.iter().map(|&v| v as f64).sum::<f64>(),
        };
        let m = sum / n_f;
        (m, m)
    } else if let Some(interleaved) = interleaved_stereo {
        let (mut sum_l, mut sum_r) = (0.0_f64, 0.0_f64);
        for &[l, r] in interleaved.as_chunks::<2>().0 {
            sum_l += l as f64;
            sum_r += r as f64;
        }
        (sum_l / n_f, sum_r / n_f)
    } else if let (Some(ls), Some(rs)) = (left.as_slice(), right.as_slice()) {
        let (mut sum_l, mut sum_r) = (0.0_f64, 0.0_f64);
        for (&l, &r) in ls.iter().zip(rs) {
            sum_l += l as f64;
            sum_r += r as f64;
        }
        (sum_l / n_f, sum_r / n_f)
    } else {
        let (mut sum_l, mut sum_r) = (0.0_f64, 0.0_f64);
        for (&l, &r) in left.iter().zip(right.iter()) {
            sum_l += l as f64;
            sum_r += r as f64;
        }
        (sum_l / n_f, sum_r / n_f)
    };
    // Low-pass biquads `[b0, b1, b2, a1, a2]`: bilinear transform with
    // prewarping, as `scipy.signal.butter(4, 150, fs=fs)`.
    let low_pass = (STEREO_LOW_CUTOFF_HZ < fs / 2.0).then(|| {
        use std::f64::consts::PI;
        let k = (PI * STEREO_LOW_CUTOFF_HZ / fs).tan();
        // The order-4 poles sit at pi/8 and 3 pi/8 off the real axis.
        [PI / 8.0, 3.0 * PI / 8.0].map(|angle| {
            let q = 1.0 / (2.0 * angle.cos());
            let a0 = 1.0 + k / q + k * k;
            [
                k * k / a0,
                2.0 * k * k / a0,
                k * k / a0,
                2.0 * (k * k - 1.0) / a0,
                (1.0 - k / q + k * k) / a0,
            ]
        })
    });
    // Transposed direct form II.
    let step = |c: &[f64; 5], x: f64, st: &mut [f64; 2]| {
        let y = c[0] * x + st[0];
        st[0] = c[1] * x - c[3] * y + st[1];
        st[1] = c[2] * x - c[4] * y;
        y
    };
    let frame_len = (STEREO_FRAME_SEC * fs).round();
    let (mut whole, mut low, mut frame) = (
        PairSums::default(),
        PairSums::default(),
        PairSums::default(),
    );
    // Filter state per section, left then right.
    let mut state = [[[0.0_f64; 2]; 2]; 2];
    let est_frames = if frame_len > 0.0 {
        (left.len() as f64 / frame_len) as usize
    } else {
        0
    };
    let mut correlations: Vec<Float> = Vec::with_capacity(est_frames);
    let mut process_pair = |l: f64, r: f64| {
        whole.add(l, r);
        frame.add(l, r);
        // A trailing partial frame is never closed, so it is dropped.
        if frame.n == frame_len {
            correlations.extend(frame.correlation());
            frame = PairSums::default();
        }
        if let Some(sections) = &low_pass {
            let (mut low_l, mut low_r) = (l - mean_l, r - mean_r);
            for (c, st) in sections.iter().zip(state.iter_mut()) {
                low_l = step(c, low_l, &mut st[0]);
                low_r = step(c, low_r, &mut st[1]);
            }
            low.add(low_l, low_r);
        }
    };
    if let Some(interleaved) = interleaved_stereo {
        for &[l, r] in interleaved.as_chunks::<2>().0 {
            process_pair(l as f64, r as f64);
        }
    } else if let (Some(ls), Some(rs)) = (left.as_slice(), right.as_slice()) {
        for (&l, &r) in ls.iter().zip(rs) {
            process_pair(l as f64, r as f64);
        }
    } else {
        for (&l, &r) in left.iter().zip(right.iter()) {
            process_pair(l as f64, r as f64);
        }
    }
    let any = !correlations.is_empty();
    // Compute mean before in-place selection reorders `correlations`.
    let correlation_mean = any.then(|| {
        let sum: f64 = correlations.iter().map(|&c| c as f64).sum();
        (sum / correlations.len() as f64) as Float
    });
    let correlation_p05 = any.then(|| {
        let pos = STEREO_CORRELATION_LOW_QUANTILE * (correlations.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let (_, lo_val, right) = correlations.select_nth_unstable_by(lo, Float::total_cmp);
        let lo_v = *lo_val as f64;
        let hi_v = if hi == lo {
            lo_v
        } else {
            right.iter().copied().min_by(Float::total_cmp).unwrap() as f64
        };
        (lo_v + (hi_v - lo_v) * (pos - lo as f64)) as Float
    });
    StereoField {
        side_ratio: whole.side_ratio(),
        // Without the filter `low` holds no samples and reads `None`.
        side_ratio_low: low.side_ratio(),
        correlation_mean,
        correlation_p05,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use ndarray::{s, Array2};

    // --- stereo_field ---

    const STEREO_RATES: [u32; 4] = [22050, 44100, 48000, 96000];
    /// Ten cycles per correlation frame, inside the low band.
    const STEREO_TONE_HZ: f64 = 10.0 * 22050.0 / 2048.0;

    fn stereo_values(s: StereoField) -> [Option<Float>; 4] {
        [
            s.side_ratio,
            s.side_ratio_low,
            s.correlation_mean,
            s.correlation_p05,
        ]
    }

    /// Channels `(l, r)` as functions of time in seconds.
    fn stereo_pair(sr: u32, secs: f64, f: impl Fn(f64) -> (f64, f64)) -> Array2<Float> {
        let n = (sr as f64 * secs) as usize;
        let mut out = Array2::zeros((2, n));
        for i in 0..n {
            let (l, r) = f(i as f64 / sr as f64);
            out[[0, i]] = l as Float;
            out[[1, i]] = r as Float;
        }
        out
    }

    /// `[side_ratio, side_ratio_low, correlation_mean, correlation_p05]` within `tol`.
    fn assert_stereo(x: &Array2<Float>, sr: u32, want: [f64; 4], tol: f64, label: &str) {
        let got = stereo_values(stereo_field(x.view(), sr));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                g.is_some_and(|g| (g as f64 - w).abs() <= tol),
                "{label} sr={sr} field {i}: {got:?} vs {want:?}"
            );
        }
    }

    #[test]
    fn test_stereo_field_exact_cases() {
        for sr in STEREO_RATES {
            let same = stereo_pair(sr, 4.0, |t| (two_tones(t), two_tones(t)));
            assert_stereo(&same, sr, [0.0, 0.0, 1.0, 1.0], 0.01, "L = R");
            // A mono file plays as L = R.
            let mono = same.slice(s![..1, ..]).to_owned();
            assert_stereo(&mono, sr, [0.0, 0.0, 1.0, 1.0], 0.01, "mono");

            let inverted = stereo_pair(sr, 4.0, |t| (two_tones(t), -two_tones(t)));
            assert_stereo(&inverted, sr, [1.0, 1.0, -1.0, -1.0], 0.01, "R = -L");

            // Panning R = a L: side share (1 - 2a / (1 + a^2)) / 2 = 0.1 at a = 0.5.
            let panned = stereo_pair(sr, 4.0, |t| (two_tones(t), 0.5 * two_tones(t)));
            assert_stereo(&panned, sr, [0.1, 0.1, 1.0, 1.0], 0.01, "R = 0.5 L");

            // One tone shifted by phi: correlation cos(phi), side share (1 - cos(phi)) / 2.
            for degrees in [60.0_f64, 120.0] {
                let phi = degrees.to_radians();
                let shifted = stereo_pair(sr, 4.0, |t| {
                    let phase = 2.0 * std::f64::consts::PI * STEREO_TONE_HZ * t;
                    (0.5 * phase.sin(), 0.5 * (phase + phi).sin())
                });
                let (c, side) = (phi.cos(), (1.0 - phi.cos()) / 2.0);
                assert_stereo(&shifted, sr, [side, side, c, c], 0.01, "phase shift");
            }

            // A constant offset in one channel is not stereo content.
            let offset = stereo_pair(sr, 4.0, |t| (two_tones(t) + 0.1, two_tones(t)));
            assert_stereo(&offset, sr, [0.0, 0.0, 1.0, 1.0], 0.01, "L = R + 0.1");
        }
    }

    #[test]
    fn test_stereo_field_independent_noise() {
        for sr in STEREO_RATES {
            // Knuth's MMIX generator; rows are filled one after the other, so
            // the channels are independent.
            let mut state = 1_u64;
            let noise = Array2::from_shape_fn((2, sr as usize * 4), |_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f64 / (1_u64 << 24) as f64 - 0.5) as Float
            });
            let [side, low, mean, p05] =
                stereo_values(stereo_field(noise.view(), sr)).map(Option::unwrap);
            assert!((side - 0.5).abs() < 0.02, "sr={sr} side {side}");
            // About 2 * 150 Hz * 4 s independent values in the low band.
            assert!((low - 0.5).abs() < 0.1, "sr={sr} low {low}");
            assert!(mean.abs() < 0.02, "sr={sr} mean {mean}");
            assert!(p05 < mean && p05 > -0.1, "sr={sr} p05 {p05}");
        }
    }

    #[test]
    fn test_stereo_field_low_band_differs_from_the_whole() {
        for sr in STEREO_RATES {
            let wide_top = stereo_pair(sr, 4.0, |t| {
                let (low, high) = (0.4 * wave(60.0, t), 0.4 * wave(2000.0, t));
                (low + high, low - high)
            });
            let got = stereo_field(wide_top.view(), sr);
            assert!(got.side_ratio_low.unwrap() < 0.01, "sr={sr} {got:?}");
            assert!(
                (got.side_ratio.unwrap() - 0.5).abs() < 0.01,
                "sr={sr} {got:?}"
            );

            let wide_bass = stereo_pair(sr, 4.0, |t| {
                let (low, high) = (0.4 * wave(60.0, t), 0.4 * wave(2000.0, t));
                (low + high, high - low)
            });
            let got = stereo_field(wide_bass.view(), sr);
            assert!(got.side_ratio_low.unwrap() > 0.99, "sr={sr} {got:?}");
            assert!(
                (got.side_ratio.unwrap() - 0.5).abs() < 0.01,
                "sr={sr} {got:?}"
            );
        }
    }

    #[test]
    fn test_stereo_field_edges() {
        for sr in STEREO_RATES {
            let n = sr as usize * 4;
            let silence = Array2::<Float>::zeros((2, n));
            assert_eq!(stereo_values(stereo_field(silence.view(), sr)), [None; 4]);
            let empty = Array2::<Float>::zeros((2, 0));
            assert_eq!(stereo_values(stereo_field(empty.view(), sr)), [None; 4]);

            // Past two channels the layout is unknown.
            let three =
                Array2::from_shape_fn((3, n), |(_, i)| two_tones(i as f64 / sr as f64) as Float);
            assert_eq!(stereo_values(stereo_field(three.view(), sr)), [None; 4]);

            // Shorter than one correlation frame: the share is defined, the correlation is not.
            let short = stereo_pair(sr, 0.05, |t| (two_tones(t), two_tones(t)));
            let got = stereo_field(short.view(), sr);
            assert_eq!(got.side_ratio, Some(0.0));
            assert_eq!([got.correlation_mean, got.correlation_p05], [None; 2]);

            // One channel empty: correlation 0 by convention, half the energy is Side.
            let one_sided = stereo_pair(sr, 4.0, |t| (two_tones(t), 0.0));
            assert_stereo(&one_sided, sr, [0.5, 0.5, 0.0, 0.0], 0.01, "R = 0");
            // A constant channel has no variance either, whatever its level.
            let flat = stereo_pair(sr, 4.0, |t| (two_tones(t), 0.3));
            assert_stereo(&flat, sr, [0.5, 0.5, 0.0, 0.0], 0.01, "R = 0.3");

            // Silent frames stay out of the statistics, with or without a
            // constant offset: counted in, they would pull the mean to -0.5.
            for offset in [0.0, 0.01] {
                let half_silent = stereo_pair(sr, 4.0, |t| {
                    let x = if t < 2.0 { two_tones(t) } else { 0.0 };
                    (x + offset, offset - x)
                });
                assert_stereo(
                    &half_silent,
                    sr,
                    [1.0, 1.0, -1.0, -1.0],
                    0.01,
                    "half silent",
                );
            }

            // Only a constant: nothing varies, so nothing is defined.
            let constant = stereo_pair(sr, 4.0, |_| (0.1, 0.3));
            assert_eq!(
                stereo_values(stereo_field(constant.view(), sr)),
                [None; 4]
            );
            // An offset on a signal without bass does not read as wide bass.
            let no_bass = stereo_pair(sr, 4.0, |t| {
                let x = 0.5 * wave(1000.0, t);
                (x + 0.1, x)
            });
            let got = stereo_field(no_bass.view(), sr);
            assert!(got.side_ratio_low.unwrap_or(0.0) < 0.01, "sr={sr} {got:?}");
            assert!(got.side_ratio.unwrap() < 0.01, "sr={sr} {got:?}");
        }
        // 43 frames at 22050 Hz, the first three inverted: the mean is 37/43 and
        // the 5th percentile lies 0.1 of the way from -1 to +1.
        let mostly_same = stereo_pair(22050, 4.0, |t| {
            let x = two_tones(t);
            (x, if t < 3.0 * 2048.0 / 22050.0 { -x } else { x })
        });
        let got = stereo_field(mostly_same.view(), 22050);
        assert!(
            (got.correlation_mean.unwrap() - 37.0 / 43.0).abs() < 1e-3,
            "{got:?}"
        );
        assert!((got.correlation_p05.unwrap() + 0.8).abs() < 1e-3, "{got:?}");
        // The low band needs its 150 Hz edge below Nyquist.
        let slow = stereo_pair(300, 4.0, |t| (wave(20.0, t), -wave(20.0, t)));
        let got = stereo_field(slow.view(), 300);
        assert_eq!(got.side_ratio_low, None);
        assert_eq!(got.side_ratio, Some(1.0));
    }

    #[test]
    fn test_stereo_field_presence_follows_requests() {
        let path = write_stereo_field_wav("presence");
        let with = analyze_file(&path, 22050, &feature_config(&["stereo_field"])).unwrap();
        let without = analyze_file(&path, 22050, &feature_config(&["rms"])).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(with.native_sample_rate, Some(48_000));
        for (got, want) in stereo_field_fields(&with).iter().zip([0.1, 0.1, 1.0, 1.0]) {
            assert!(
                got.is_some_and(|g| (g - want).abs() < 0.01),
                "{got:?} vs {want}"
            );
        }
        assert_eq!(stereo_field_fields(&without), [None; 4]);
    }

    #[test]
    fn test_stereo_field_views_matches_contiguous_and_interleaved_bit_for_bit() {
        let sr = 44_100;
        let contig = stereo_pair(sr, 2.0, |t| (two_tones(t) + 0.03, 0.6 * wave(333.0, t)));
        let n = contig.ncols();
        let mut interleaved = Vec::with_capacity(2 * n);
        for i in 0..n {
            interleaved.push(contig[[0, i]]);
            interleaved.push(contig[[1, i]]);
        }
        let inter_view = ArrayView2::from_shape((n, 2), &interleaved)
            .unwrap()
            .reversed_axes();
        assert_eq!(inter_view.strides(), &[1, 2]);

        let views = [contig.row(0), contig.row(1)];
        let from_views = stereo_field_views(&views, sr);
        let from_contig = stereo_field(contig.view(), sr);
        let from_inter = stereo_field(inter_view, sr);
        assert_eq!(from_views, from_contig);
        assert_eq!(from_views, from_inter);

        // Mono and >2 channels match as well.
        let mono_arr = contig.slice(s![..1, ..]).to_owned();
        assert_eq!(
            stereo_field_views(&[mono_arr.row(0)], sr),
            stereo_field(mono_arr.view(), sr)
        );
        let three_views = [contig.row(0), contig.row(1), contig.row(0)];
        assert_eq!(stereo_field_fields_raw(stereo_field_views(&three_views, sr)), [None; 4]);
    }

    fn stereo_field_fields_raw(sf: StereoField) -> [Option<Float>; 4] {
        [
            sf.side_ratio,
            sf.side_ratio_low,
            sf.correlation_mean,
            sf.correlation_p05,
        ]
    }
}
