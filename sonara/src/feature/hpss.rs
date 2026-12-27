//! Streaming median-filter separation: the percussive share (`hpss`) and energy per frame
//! (`bar_levels`, `structure`).

use std::collections::VecDeque;

use rayon::prelude::*;

use crate::types::Float;

// ---- HPSS percussive ratio (median-filter separation), f32 cells, f64 sums ----

// The default kernel of `librosa.decompose.hpss`, 31 frames by 31 bins at
// librosa's default resolution (22050 Hz, n_fft 2048, hop 512), in seconds and
// hertz so that it spans the same time and frequency at every sample rate.
// 31 * 512 / 22050 s (0.72 s) by 31 * 22050 / 2048 Hz (334 Hz).
const HPSS_KERNEL: u64 = 31;
const HPSS_KERNEL_SR: u64 = 22050;
const HPSS_KERNEL_N_FFT: u64 = 2048;
const HPSS_KERNEL_HOP: u64 = 512;

/// The kernel in `(frames, bins)` of a pass at `sr`, converted as the FMP
/// reference code does (`libfmp.c8.hps`: rounded up, then made odd, so a
/// window has one middle element and is centred on its cell). In integers:
/// 22050 Hz gives exactly 31 by 31.
pub(crate) fn hpss_kernel(sr: u32, n_fft: usize, hop: usize) -> (usize, usize) {
    let (sr, n_fft, hop) = (sr as u64, n_fft as u64, hop as u64);
    let odd = |num: u64, den: u64| (num.div_ceil(den) | 1) as usize;
    (
        odd(HPSS_KERNEL * HPSS_KERNEL_HOP * sr, HPSS_KERNEL_SR * hop),
        odd(HPSS_KERNEL * HPSS_KERNEL_SR * n_fft, HPSS_KERNEL_N_FFT * sr),
    )
}

/// The in-range index that position `i` of an axis of length `n` mirrors to,
/// the edge sample repeated (`scipy.ndimage` `reflect`: d c b a | a b c d |
/// d c b a), folding as often as a short axis needs.
fn hpss_reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    if (0..n).contains(&i) {
        return i as usize;
    }
    let m = i.rem_euclid(2 * n);
    (if m < n { m } else { 2 * n - 1 - m }) as usize
}

/// Replaces one `old` by `new` in the sorted window `win`, keeping it sorted.
fn hpss_window_replace(win: &mut [Float], old: Float, new: Float) {
    let from = win.partition_point(|w| w.total_cmp(&old).is_lt());
    debug_assert!(win[from].to_bits() == old.to_bits());
    let to = win.partition_point(|w| w.total_cmp(&new).is_lt());
    if to > from {
        win.copy_within(from + 1..to, from);
        win[to - 1] = new;
    } else {
        win.copy_within(to..from, to + 1);
        win[to] = new;
    }
}

/// Comparators `(low, high)` that leave the middle pair of 30 values on wires
/// 14 and 15: Batcher's odd-even merge sort (1968) of 32 wires, less the
/// comparators on wires 30 and 31, which hold +inf and never move, and those
/// that do not reach the middle pair. Built from the last stage back; the
/// comparators of one stage touch different wires.
const HPSS_MIDDLE: [(usize, usize); 148] = {
    let mut net = [(0, 0); 148];
    let mut left = net.len();
    let mut needed = 0b11_u32 << 14;
    let mut p = 16;
    while p > 0 {
        let mut d = 1;
        while d <= p {
            let mut a = d % p;
            while a + d < 30 {
                let (b, pair) = (a + d, 1 << a | 1 << (a + d));
                if ((a - d % p) / d) & 1 == 0 && a / (2 * p) == b / (2 * p) && needed & pair != 0 {
                    needed |= pair;
                    left -= 1;
                    net[left] = (a, b);
                }
                a += 1;
            }
            d *= 2;
        }
        p /= 2;
    }
    assert!(left == 0);
    net
};

/// `hpss_median_31` over an already-padded slice of length `count + 30`, writing
/// `count` medians into `out`. `split0` and `split1` are caller-provided scratch
/// buffers reused across bins.
pub(crate) fn hpss_median_31_padded(
    padded: &[Float],
    out: &mut [Float],
    split0: &mut Vec<Float>,
    split1: &mut Vec<Float>,
) {
    const PAIRS: usize = 32;
    let count = out.len();
    let half = count.div_ceil(2 * PAIRS) * PAIRS;
    let split_len = half + 15;
    split0.clear();
    split1.clear();
    split0.reserve(split_len);
    split1.reserve(split_len);
    for i in 0..split_len {
        let i0 = 2 * i;
        let i1 = i0 + 1;
        split0.push(if i0 < padded.len() { padded[i0] } else { 0.0 });
        split1.push(if i1 < padded.len() { padded[i1] } else { 0.0 });
    }
    let split = [split0.as_slice(), split1.as_slice()];
    for start in (0..half).step_by(PAIRS) {
        let row = |r: usize| -> [Float; PAIRS] {
            let from = &split[r % 2][start + r / 2..][..PAIRS];
            std::array::from_fn(|i| from[i])
        };
        let mut shared: [_; 30] = std::array::from_fn(|r| row(r + 1));
        for (a, b) in HPSS_MIDDLE {
            let (low, high) = shared.split_at_mut(b);
            for (x, y) in low[a].iter_mut().zip(&mut high[0]) {
                (*x, *y) = if *x < *y { (*x, *y) } else { (*y, *x) };
            }
        }
        let (first, last) = (row(0), row(31));
        let base_j = 2 * start;
        for (i, (&a, &b)) in first.iter().zip(&last).enumerate() {
            let (lo, hi) = (shared[14][i], shared[15][i]);
            let j0 = base_j + 2 * i;
            if j0 < count {
                out[j0] = a.clamp(lo, hi);
            }
            if j0 + 1 < count {
                out[j0 + 1] = b.clamp(lo, hi);
            }
        }
    }
}

/// `hpss_median` for `k` = 31, 64 cells at a time without a branch on the
/// data. The windows of cells `j` and `j + 1` share 30 values; with `lo <= hi`
/// the middle two of those, the median is the window's own value held to
/// `lo..=hi`.
fn hpss_median_31(x: &[Float]) -> Vec<Float> {
    let mut padded = Vec::with_capacity(x.len() + 30);
    for i in -15..(x.len() as isize + 15) {
        padded.push(x[hpss_reflect(i, x.len())]);
    }
    let mut out = vec![0.0; x.len()];
    let (mut split0, mut split1) = (Vec::new(), Vec::new());
    hpss_median_31_padded(&padded, &mut out, &mut split0, &mut split1);
    out
}

/// Median of `x` over the `k` values centred on each index (`k` odd), the axis
/// mirrored at both ends: one sorted window, one value replaced per step.
/// The branch-free form of 31 needs `<` to order like `total_cmp`: no NaN and
/// no sign bit, so all bits up to those of +inf.
pub(crate) fn hpss_median(x: &[Float], k: usize) -> Vec<Float> {
    let ordered = |ok: bool, v: &Float| ok & (v.to_bits() <= Float::INFINITY.to_bits());
    if k == 31 && x.iter().fold(true, ordered) {
        return hpss_median_31(x);
    }
    let half = (k / 2) as isize;
    let at = |i: isize| x[hpss_reflect(i, x.len())];
    let mut win: Vec<Float> = (-half..=half).map(at).collect();
    win.sort_unstable_by(Float::total_cmp);
    (0..x.len() as isize)
        .map(|j| {
            let median = win[k / 2];
            hpss_window_replace(&mut win, at(j - half), at(j + half + 1));
            median
        })
        .collect()
}

/// Streaming state of the separation. The harmonic estimate of a frame is
/// a median over `kernel` frames centred on it, so a frame
/// waits here until its look-ahead has arrived or the track has ended;
/// memory stays at the chunk plus one kernel of columns.
pub(crate) struct HpssStream {
    /// Frames in the harmonic (time) window, odd.
    kernel: usize,
    n_frames: usize,
    /// `(|X|, its median over frequency)` of frames `first..first + cols.len()`:
    /// the waiting frames and the earlier ones their windows still read.
    cols: VecDeque<(Vec<Float>, Vec<Float>)>,
    first: usize,
    /// First frame not yet in the sums.
    next: usize,
    /// Per bin, the sorted time window of the last frame added to the sums.
    windows: Vec<Float>,
    /// Medians over time of the frames being added, bin-major; reused.
    harmonic: Vec<Float>,
    sum_h: f64,
    sum_p: f64,
}

impl HpssStream {
    pub(crate) fn new(n_bins: usize, n_frames: usize, kernel: usize) -> Self {
        Self {
            kernel,
            n_frames,
            cols: VecDeque::new(),
            first: 0,
            next: 0,
            windows: vec![0.0; n_bins * kernel],
            harmonic: Vec::new(),
            sum_h: 0.0,
            sum_p: 0.0,
        }
    }

    /// Takes the next frames' columns, in frame order, and adds every frame
    /// whose window is complete to the sums. Medians are exact and each
    /// frame's sums are added in frame order, so neither the chunking nor
    /// `parallel` changes a bit of the result. Returns Σh², Σp² of each frame
    /// added.
    pub(crate) fn push(
        &mut self,
        chunk: impl Iterator<Item = (Vec<Float>, Vec<Float>)>,
        parallel: bool,
    ) -> Vec<(f64, f64)> {
        self.cols.extend(chunk);
        let (k, half) = (self.kernel, self.kernel / 2);
        let reach = half as isize;
        let arrived = self.first + self.cols.len();
        // At the end of the track the window mirrors at the right edge instead.
        let ready = if arrived == self.n_frames {
            arrived
        } else {
            arrived.saturating_sub(half)
        };
        let (next, count) = (self.next, ready.saturating_sub(self.next));
        if count == 0 {
            return Vec::new();
        }
        let (cols, first, n_frames) = (&self.cols, self.first, self.n_frames);
        let n_bins = self.windows.len() / k;
        // |X| of bin `b` in the frame that time position `i` mirrors to.
        let at = |i: isize, b: usize| cols[hpss_reflect(i, n_frames) - first].0[b];

        // Harmonic estimate: per bin, compute time medians for frames `next..next+count`.
        self.harmonic.resize(n_bins * count, 0.0);
        if k == 31 {
            // Fast path for k == 31: gather 16 adjacent bins (one 64-byte cache line
            // per frame) into an L1-resident tile and apply the branch-free `HPSS_MIDDLE`
            // sorting network along time. Falls back to `hpss_window_replace` on any
            // bin holding negative or NaN values.
            const BIN_TILE: usize = 16;
            let n_src = count + 30;
            let col_indices: Vec<usize> = (0..n_src)
                .map(|u| hpss_reflect(next as isize - 15 + u as isize, n_frames) - first)
                .collect();

            struct TimeTileScratch {
                tile: Vec<[Float; BIN_TILE]>,
                padded: Vec<Float>,
                split0: Vec<Float>,
                split1: Vec<Float>,
                win: [Float; 31],
            }
            let make_scratch = || TimeTileScratch {
                tile: vec![[0.0; BIN_TILE]; n_src],
                padded: vec![0.0; n_src],
                split0: Vec::new(),
                split1: Vec::new(),
                win: [0.0; 31],
            };
            let process_bin_tile = |scratch: &mut TimeTileScratch,
                                    (tile_idx, out_group): (usize, &mut [Float])| {
                let b0 = tile_idx * BIN_TILE;
                let nb = (n_bins - b0).min(BIN_TILE);
                for (u, &ci) in col_indices.iter().enumerate() {
                    let src = &cols[ci].0[b0..b0 + nb];
                    scratch.tile[u][..nb].copy_from_slice(src);
                }
                for bi in 0..nb {
                    let mut ordered = true;
                    for u in 0..n_src {
                        let v = scratch.tile[u][bi];
                        ordered &= v.to_bits() <= Float::INFINITY.to_bits();
                        scratch.padded[u] = v;
                    }
                    let out = &mut out_group[bi * count..(bi + 1) * count];
                    if ordered {
                        hpss_median_31_padded(
                            &scratch.padded,
                            out,
                            &mut scratch.split0,
                            &mut scratch.split1,
                        );
                    } else {
                        scratch.win.copy_from_slice(&scratch.padded[..31]);
                        scratch.win.sort_unstable_by(Float::total_cmp);
                        for (j, median) in out.iter_mut().enumerate() {
                            if j > 0 {
                                hpss_window_replace(
                                    &mut scratch.win,
                                    scratch.padded[j - 1],
                                    scratch.padded[j + 30],
                                );
                            }
                            *median = scratch.win[15];
                        }
                    }
                }
            };
            let group_stride = BIN_TILE * count;
            if parallel {
                self.harmonic
                    .par_chunks_mut(group_stride)
                    .enumerate()
                    .for_each_init(make_scratch, process_bin_tile);
            } else {
                let mut scratch = make_scratch();
                for (tile_idx, out_group) in self.harmonic.chunks_mut(group_stride).enumerate() {
                    process_bin_tile(&mut scratch, (tile_idx, out_group));
                }
            }
        } else {
            let slide = |(b, (win, out)): (usize, (&mut [Float], &mut [Float]))| {
                for (j, median) in out.iter_mut().enumerate() {
                    let t = (next + j) as isize;
                    if t == 0 {
                        for (i, w) in win.iter_mut().enumerate() {
                            *w = at(i as isize - reach, b);
                        }
                        win.sort_unstable_by(Float::total_cmp);
                    } else {
                        hpss_window_replace(win, at(t - 1 - reach, b), at(t + reach, b));
                    }
                    *median = win[half];
                }
            };
            if parallel {
                self.windows
                    .par_chunks_mut(k)
                    .zip(self.harmonic.par_chunks_mut(count))
                    .enumerate()
                    .for_each(slide);
            } else {
                self.windows
                    .chunks_mut(k)
                    .zip(self.harmonic.chunks_mut(count))
                    .enumerate()
                    .for_each(slide);
            }
        }

        // Soft mask (power 2, margin 1) and one frame's Σh², Σp² over its bins.
        // Tiled by 16 frames so inner reads of `harmonic[b * count + j0..j1]`
        // are contiguous cache lines while each frame sums bins in exact `0..n_bins` order.
        const FRAME_TILE: usize = 16;
        let harmonic = &self.harmonic;
        let tile_sums = |j0: usize| -> ([f64; FRAME_TILE], [f64; FRAME_TILE], usize) {
            let len = (count - j0).min(FRAME_TILE);
            let mut sum_h = [0.0_f64; FRAME_TILE];
            let mut sum_p = [0.0_f64; FRAME_TILE];
            let frame_cols: [&(Vec<Float>, Vec<Float>); FRAME_TILE] = std::array::from_fn(|dj| {
                let idx = if dj < len {
                    next + j0 + dj - first
                } else {
                    next + j0 - first
                };
                &cols[idx]
            });
            for b in 0..n_bins {
                let h_row = &harmonic[b * count + j0..b * count + j0 + len];
                for dj in 0..len {
                    let (mag, percussive) = frame_cols[dj];
                    let s = mag[b];
                    let pm = percussive[b];
                    let hm = h_row[dj];
                    let (wh, wp) = (hm * hm, pm * pm);
                    let tot = wh + wp;
                    let (h, p) = if tot > 0.0 {
                        (s * wh / tot, s * wp / tot)
                    } else {
                        (0.5 * s, 0.5 * s)
                    };
                    sum_h[dj] += h as f64 * h as f64;
                    sum_p[dj] += p as f64 * p as f64;
                }
            }
            (sum_h, sum_p, len)
        };
        let n_tiles = count.div_ceil(FRAME_TILE);
        let tile_results: Vec<([f64; FRAME_TILE], [f64; FRAME_TILE], usize)> = if parallel {
            (0..n_tiles)
                .into_par_iter()
                .map(|ti| tile_sums(ti * FRAME_TILE))
                .collect()
        } else {
            (0..n_tiles).map(|ti| tile_sums(ti * FRAME_TILE)).collect()
        };
        let mut sums = Vec::with_capacity(count);
        for (sh, sp, len) in tile_results {
            for dj in 0..len {
                let pair = (sh[dj], sp[dj]);
                self.sum_h += pair.0;
                self.sum_p += pair.1;
                sums.push(pair);
            }
        }

        self.next = ready;
        // The next slide still reads frame `next - 1 - half`; mirrored
        // positions never reach further back.
        while self.first + half + 1 < self.next {
            self.cols.pop_front();
            self.first += 1;
        }
        sums
    }

    /// Σp² / (Σh² + Σp²); 0 when the track holds no energy.
    pub(crate) fn ratio(&self) -> Float {
        let total = self.sum_h + self.sum_p;
        if total > 0.0 {
            (self.sum_p / total) as Float
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::augment::merge_feature_fields;
    use crate::analyze::pipeline::{analyze_signal_inner, FRAME_CHUNK, HOP_LENGTH};
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use crate::core::spectrum;
    use crate::feature::zero_crossing::validated_zero_crossing_rate;
    use crate::types::{PadMode, WindowSpec};
    use ndarray::{s, Array1, Array2};
    use std::f32::consts::PI;

    // --- hpss ---

    fn hpss_of(y: &Array1<Float>, config: &AnalysisConfig) -> Option<Float> {
        let r = analyze_signal(y.view(), 22050, config).unwrap();
        r.hpss_percussive_ratio
    }

    /// `features=["hpss"]` alone, the fused pass cut into chunks of `chunk` frames.
    fn hpss_chunked(y: &Array1<Float>, chunk: usize) -> Float {
        let config = feature_config(&["hpss"]);
        let zcr = validated_zero_crossing_rate(y.view()).unwrap();
        let measured = measured(y, 22050, &config);
        analyze_signal_inner(y.view(), 22050, false, zcr, &config, chunk, measured)
            .unwrap()
            .hpss_percussive_ratio
            .unwrap()
    }

    /// The ratio of `y` straight from the definition with a `(frames, bins)`
    /// kernel, and the frame count, on the full magnitude matrix of the
    /// library STFT (same framing as the main pass).
    fn hpss_reference(y: &Array1<Float>, kernel: (usize, usize)) -> (Float, usize) {
        let hann = WindowSpec::Named("hann".into());
        let stft = spectrum::stft(
            y.view(),
            2048,
            Some(HOP_LENGTH),
            None,
            &hann,
            true,
            PadMode::Constant,
        )
        .unwrap();
        let mag = stft.mapv(|c| c.norm_sqr().sqrt());
        (hpss_reference_of(&mag, kernel), mag.ncols())
    }

    /// The ratio of a `[bins x frames]` magnitude matrix with a `(frames,
    /// bins)` kernel: every window collected with indices mirrored by
    /// repeated folding and sorted whole.
    fn hpss_reference_of(mag: &Array2<Float>, kernel: (usize, usize)) -> Float {
        let (bins, frames) = mag.dim();
        let fold = |mut i: isize, n: usize| {
            let n = n as isize;
            while !(0..n).contains(&i) {
                i = if i < 0 { -i - 1 } else { 2 * n - 1 - i };
            }
            i as usize
        };
        let median = |mut window: Vec<Float>| {
            window.sort_by(|a, b| a.partial_cmp(b).unwrap());
            window[window.len() / 2]
        };
        let over_frames = (kernel.0 / 2) as isize;
        let over_bins = (kernel.1 / 2) as isize;
        let (mut sum_h, mut sum_p) = (0.0_f64, 0.0_f64);
        for t in 0..frames {
            let (mut frame_h, mut frame_p) = (0.0_f64, 0.0_f64);
            for b in 0..bins {
                let (ti, bi) = (t as isize, b as isize);
                let hm = median(
                    (ti - over_frames..=ti + over_frames)
                        .map(|i| mag[(b, fold(i, frames))])
                        .collect(),
                );
                let pm = median(
                    (bi - over_bins..=bi + over_bins)
                        .map(|i| mag[(fold(i, bins), t)])
                        .collect(),
                );
                let (s, wh, wp) = (mag[(b, t)], hm * hm, pm * pm);
                let tot = wh + wp;
                let (h, p) = if tot > 0.0 {
                    (s * wh / tot, s * wp / tot)
                } else {
                    (0.5 * s, 0.5 * s)
                };
                frame_h += (h as f64).powi(2);
                frame_p += (p as f64).powi(2);
            }
            sum_h += frame_h;
            sum_p += frame_p;
        }
        let total = sum_h + sum_p;
        let ratio = if total > 0.0 { sum_p / total } else { 0.0 };
        ratio as Float
    }

    #[test]
    fn test_hpss_kernel_scales_with_sample_rate() {
        assert_eq!(hpss_kernel(16000, 2048, 512), (23, 43));
        // librosa's default kernel at librosa's default resolution.
        assert_eq!(hpss_kernel(22050, 2048, 512), (31, 31));
        assert_eq!(hpss_kernel(44100, 2048, 512), (63, 17));
        assert_eq!(hpss_kernel(48000, 2048, 512), (69, 15));
    }

    #[test]
    fn test_hpss_stream_matches_reference_on_sparse_matrices() {
        // 60 % zeros and two repeated levels: ties in every window, cells
        // whose two medians are both 0 (split evenly), axes shorter than a
        // kernel, chunks shorter than the look-ahead. The kernels of 22050
        // and 44100 Hz.
        let mut state = 7_u32;
        for (bins, frames) in [(40, 1), (3, 50), (64, 45), (33, 70)] {
            let mag = Array2::from_shape_fn((bins, frames), |_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = (state >> 8) as Float / 16_777_216.0;
                if u < 0.6 {
                    0.0
                } else {
                    (u * 4.0).floor() * 0.25
                }
            });
            for kernel in [(31, 31), (63, 17)] {
                let want = hpss_reference_of(&mag, kernel);
                assert!(
                    want > 0.0 && want < 1.0,
                    "{bins}x{frames} {kernel:?}: {want}"
                );
                for chunk in [frames, 11, 4, 1] {
                    for parallel in [false, true] {
                        let mut stream = HpssStream::new(bins, frames, kernel.0);
                        for base in (0..frames).step_by(chunk) {
                            let columns = (base..(base + chunk).min(frames)).map(|t| {
                                let column = mag.column(t).to_vec();
                                let percussive = hpss_median(&column, kernel.1);
                                (column, percussive)
                            });
                            stream.push(columns, parallel);
                        }
                        let got = stream.ratio();
                        assert!(
                            (got - want).abs() < 1e-6,
                            "{bins}x{frames} {kernel:?}, chunk {chunk}, parallel {parallel}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_hpss_presence_follows_requests() {
        let y = hpss_mix(3);
        // Opt-in: Compact and Playlist leave it out, Full computes it.
        for config in [compact(), playlist()] {
            assert_eq!(hpss_of(&y, &config), None);
        }
        assert_eq!(hpss_of(&y, &feature_config(&["mfcc"])), None);
        // On its own it needs no extended pass and reads the same magnitudes.
        let only = feature_config(&["hpss"]);
        assert!(!only.needs_extended());
        let r = hpss_of(&y, &only).unwrap();
        assert!(r > 0.0 && r < 1.0, "{r}");
        assert_eq!(hpss_of(&y, &full()), Some(r));
        assert_eq!(hpss_of(&y, &feature_config(&["hpss", "mfcc"])), Some(r));
    }

    #[test]
    fn test_hpss_known_answers() {
        let config = feature_config(&["hpss"]);
        let tone = sine(440.0, 22050, 3.0);
        let r = hpss_of(&tone, &config).unwrap();
        assert!(r < 0.01, "sine: {r}");

        let stack = Array1::from_shape_fn(22050 * 3, |i| {
            let t = i as Float / 22050.0;
            (1..=8)
                .map(|k| 0.2 * (2.0 * PI * 220.0 * k as Float * t).sin() / k as Float)
                .sum::<Float>()
        });
        let r = hpss_of(&stack, &config).unwrap();
        assert!(r < 0.01, "harmonic stack: {r}");

        let mut clicks = Array1::<Float>::zeros(tone.len());
        for i in hpss_click_positions(clicks.len()) {
            clicks[i] = 1.0;
        }
        let r = hpss_of(&clicks, &config).unwrap();
        assert!(r > 0.99, "clicks: {r}");

        // Clicks carrying as much time-domain energy as the sine.
        let energy: f64 = tone.iter().map(|&v| (v as f64).powi(2)).sum();
        let n_clicks = hpss_click_positions(tone.len()).count();
        let mut both = tone.clone();
        for i in hpss_click_positions(both.len()) {
            both[i] += (energy / n_clicks as f64).sqrt() as Float;
        }
        let r = hpss_of(&both, &config).unwrap();
        assert!((r - 0.5).abs() < 0.02, "sine + clicks: {r}");

        // Digital silence: no energy to split, 0.0 rather than an abstention.
        let z = Array1::<Float>::zeros(22050 * 2);
        assert_eq!(hpss_of(&z, &config), Some(0.0));
    }

    #[test]
    fn test_hpss_matches_brute_force_reference() {
        let y = hpss_mix(3);
        let (want, frames) = hpss_reference(&y, (31, 31));
        assert_eq!(frames, 1 + y.len() / HOP_LENGTH);
        let got = hpss_of(&y, &feature_config(&["hpss"])).unwrap();
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }

    #[test]
    fn test_hpss_at_44100_matches_brute_force_reference() {
        // The same samples read at 44100 Hz: twice the frames, half the bins.
        let y = hpss_mix(3);
        let (want, _) = hpss_reference(&y, (63, 17));
        // The 22050 Hz kernel would not pass the comparison below.
        let (other, _) = hpss_reference(&y, (31, 31));
        assert!((want - other).abs() > 1e-4, "{want} vs {other}");
        let r = analyze_signal(y.view(), 44100, &feature_config(&["hpss"])).unwrap();
        let got = r.hpss_percussive_ratio.unwrap();
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }

    #[test]
    fn test_hpss_chunking_is_bit_identical() {
        // 13 s is 560 frames: more than one chunk of FRAME_CHUNK.
        let y = hpss_mix(13);
        let zcr = validated_zero_crossing_rate(y.view()).unwrap();
        let config = feature_config(&["hpss", "spectral_texture", "tuning"]);
        let extended = config.needs_extended();
        let run = |chunk| {
            let measured = measured(&y, 22050, &config);
            analyze_signal_inner(y.view(), 22050, extended, zcr, &config, chunk, measured).unwrap()
        };
        let whole = run(usize::MAX);
        assert!(whole
            .hpss_percussive_ratio
            .is_some_and(|r| r > 0.0 && r < 1.0));
        // Chunks longer and shorter than the look-ahead; every output matches.
        for chunk in [FRAME_CHUNK, 7, 1] {
            assert_eq!(run(chunk), whole, "chunk {chunk}");
        }
        assert_eq!(
            hpss_chunked(&y, 1).to_bits(),
            whole.hpss_percussive_ratio.unwrap().to_bits()
        );
    }

    #[test]
    fn test_hpss_short_inputs_match_reference() {
        // 1, 2, 5 and 12 frames are fewer than the look-ahead, 20 fewer than
        // the kernel: the time window folds back, more than once on the shortest.
        let mix = hpss_mix(1);
        for (len, frames) in [(300, 1), (700, 2), (2300, 5), (6000, 12), (10000, 20)] {
            // The slice holds the click at 5512.
            let y = mix.slice(s![5400..5400 + len]).to_owned();
            let (want, n) = hpss_reference(&y, (31, 31));
            assert_eq!(n, frames);
            assert!(want > 0.0 && want < 1.0, "{frames} frames: {want}");
            for chunk in [usize::MAX, 3, 1] {
                let got = hpss_chunked(&y, chunk);
                assert!(
                    (got - want).abs() < 1e-6,
                    "{frames} frames, chunk {chunk}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn test_hpss_stream_k31_matches_generic_across_chunks() {
        // Explicit bit-identity check between the k == 31 sorting-network time path
        // (and tiled frame_sums) and a direct window-replace reference across chunk sizes.
        let n_bins = 67;
        let n_frames = 143;
        let cols: Vec<(Vec<Float>, Vec<Float>)> = (0..n_frames)
            .map(|t| {
                let mag: Vec<Float> = (0..n_bins)
                    .map(|b| {
                        let v = ((t * 17 + b * 31) % 97) as Float * 0.013
                            + if t % 11 == 0 { 0.8 } else { 0.0 };
                        v.max(0.0)
                    })
                    .collect();
                let perc = hpss_median(&mag, 31);
                (mag, perc)
            })
            .collect();

        // Generic hpss_window_replace reference over all frames.
        let mut ref_harm = vec![0.0 as Float; n_bins * n_frames];
        for b in 0..n_bins {
            let mut win: Vec<Float> = (-15isize..=15)
                .map(|i| cols[hpss_reflect(i, n_frames)].0[b])
                .collect();
            win.sort_unstable_by(Float::total_cmp);
            for t in 0..n_frames {
                if t > 0 {
                    hpss_window_replace(
                        &mut win,
                        cols[hpss_reflect(t as isize - 16, n_frames)].0[b],
                        cols[hpss_reflect(t as isize + 15, n_frames)].0[b],
                    );
                }
                ref_harm[b * n_frames + t] = win[15];
            }
        }
        let ref_sums: Vec<(f64, f64)> = (0..n_frames)
            .map(|t| {
                let (mag, perc) = &cols[t];
                let (mut sh, mut sp) = (0.0_f64, 0.0_f64);
                for b in 0..n_bins {
                    let (s, pm, hm) = (mag[b], perc[b], ref_harm[b * n_frames + t]);
                    let (wh, wp) = (hm * hm, pm * pm);
                    let tot = wh + wp;
                    let (h, p) = if tot > 0.0 {
                        (s * wh / tot, s * wp / tot)
                    } else {
                        (0.5 * s, 0.5 * s)
                    };
                    sh += h as f64 * h as f64;
                    sp += p as f64 * p as f64;
                }
                (sh, sp)
            })
            .collect();

        for chunk_size in [1usize, 7, 31, 64, 512] {
            for parallel in [false, true] {
                let mut stream = HpssStream::new(n_bins, n_frames, 31);
                let mut got = Vec::with_capacity(n_frames);
                for chunk in cols.chunks(chunk_size) {
                    got.extend(stream.push(chunk.iter().cloned(), parallel));
                }
                assert_eq!(got.len(), ref_sums.len());
                for (t, (&(gh, gp), &(rh, rp))) in got.iter().zip(&ref_sums).enumerate() {
                    assert_eq!(
                        gh.to_bits(),
                        rh.to_bits(),
                        "h mismatch chunk={chunk_size} par={parallel} t={t}"
                    );
                    assert_eq!(
                        gp.to_bits(),
                        rp.to_bits(),
                        "p mismatch chunk={chunk_size} par={parallel} t={t}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_hpss_augment_merge_moves_field() {
        let y = hpss_mix(3);
        let mut out = analyze_signal(y.view(), 22050, &compact()).unwrap();
        let fresh = analyze_signal(y.view(), 22050, &feature_config(&["hpss"])).unwrap();
        merge_feature_fields(&mut out, &fresh, "hpss");
        assert!(out.hpss_percussive_ratio.is_some());
        assert_eq!(out.hpss_percussive_ratio, fresh.hpss_percussive_ratio);
    }

    #[test]
    fn test_hpss_request_leaves_other_fields_untouched() {
        let y = hpss_mix(3);
        let requests: [&[&str]; 2] = [
            &["tuning", "mel_bands"],
            &[
                "bpm",
                "mfcc",
                "chroma",
                "spectral_shape",
                "spectral_texture",
                "tuning",
                "key",
            ],
        ];
        for names in requests {
            let without = analyze_signal(y.view(), 22050, &feature_config(names)).unwrap();
            let with_hpss = feature_config(&[names, &["hpss"]].concat());
            let mut with = analyze_signal(y.view(), 22050, &with_hpss).unwrap();
            assert!(with.hpss_percussive_ratio.take().is_some());
            with.provenance.requested_features = without.provenance.requested_features.clone();
            assert_eq!(with, without);
        }
    }
}
