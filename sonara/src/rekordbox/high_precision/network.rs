//! madmom's downbeat network (Böck, Krebs & Widmer, ISMIR 2016), the network behind
//! Rekordbox's high precision grid: beat and downbeat activations at 100 frames per second.
//!
//! Three STFTs (frames of 1024, 2048 and 4096 samples, hop 441, periodic Hann window,
//! centred) go through logarithmic filterbanks of 3, 6 and 12 bands per octave and
//! `log10(1 + x)`; each band and its rise since the frame 1, 1 and 2 frames earlier make
//! 314 values per frame. Three bidirectional peephole LSTM layers of 25 units and a
//! softmax over (no beat, beat, downbeat) follow. madmom averages eight networks;
//! Rekordbox uses fold 8 where the tempo is constant and fold 7 where it changes.
//!
//! The weights are data under their own licence: see `sonara/models/madmom`.

use std::sync::OnceLock;

use realfft::RealFftPlanner;

const HOP: usize = 441;
/// Frame size, bands and distance (frames) of the difference, per STFT.
const STFTS: [(usize, usize, usize); 3] = [(1024, 21, 1), (2048, 45, 1), (4096, 91, 2)];
/// Values per frame: every band and its difference.
const FEATURES: usize = 2 * (21 + 45 + 91);
const LAYERS: usize = 3;
const UNITS: usize = 25;
/// Input gate, forget gate, cell and output gate of every unit.
const GATES: usize = 4 * UNITS;
const CLASSES: usize = 3;

/// One filterbank band: its first bin and the weights from there on.
struct Band {
    first: usize,
    weights: Vec<f32>,
}

/// One direction of a peephole LSTM layer; matrices are row-major, one row per input.
struct Lstm {
    kernel: Vec<f32>,
    recurrent: Vec<f32>,
    bias: Vec<f32>,
    peephole_input: Vec<f32>,
    peephole_forget: Vec<f32>,
    peephole_output: Vec<f32>,
}

pub(crate) struct Network {
    /// Forward and backward cell per layer.
    layers: Vec<[Lstm; 2]>,
    dense: Vec<f32>,
    dense_bias: Vec<f32>,
}

impl Network {
    /// The network for a constant tempo (madmom's fold 8).
    pub(crate) fn constant_tempo() -> &'static Network {
        static NETWORK: OnceLock<Network> = OnceLock::new();
        NETWORK.get_or_init(|| {
            Network::parse(include_bytes!(
                "../../../models/madmom/downbeats_blstm_8.bin"
            ))
        })
    }

    /// The network for a tempo that changes (madmom's fold 7).
    pub(crate) fn varied_tempo() -> &'static Network {
        static NETWORK: OnceLock<Network> = OnceLock::new();
        NETWORK.get_or_init(|| {
            Network::parse(include_bytes!(
                "../../../models/madmom/downbeats_blstm_7.bin"
            ))
        })
    }

    /// Reads the arrays in the order `scripts/convert_beat_model.py` wrote them.
    fn parse(bytes: &[u8]) -> Network {
        let mut values = floats(bytes);
        let mut take = |n: usize| -> Vec<f32> { values.by_ref().take(n).collect() };
        let layers = (0..LAYERS)
            .map(|layer| {
                let inputs = if layer == 0 { FEATURES } else { 2 * UNITS };
                let mut cell = || Lstm {
                    kernel: take(inputs * GATES),
                    recurrent: take(UNITS * GATES),
                    bias: take(GATES),
                    peephole_input: take(UNITS),
                    peephole_forget: take(UNITS),
                    peephole_output: take(UNITS),
                };
                [cell(), cell()]
            })
            .collect();
        let dense = take(2 * UNITS * CLASSES);
        let dense_bias = take(CLASSES);
        assert!(
            dense_bias.len() == CLASSES && values.next().is_none(),
            "the model file must hold exactly the arrays of the network"
        );
        Network {
            layers,
            dense,
            dense_bias,
        }
    }

    /// Beat and downbeat activations of every 441 samples of a mono signal, 10 ms at the
    /// 44.1 kHz the network was trained at.
    pub(crate) fn activations(&self, mono: &[f32]) -> Vec<[f32; 2]> {
        accelerated!(self.activations_inlined(mono))
    }

    #[inline(always)]
    fn activations_inlined(&self, mono: &[f32]) -> Vec<[f32; 2]> {
        let mut x = features(mono);
        for [forward, backward] in &self.layers {
            let n = 1 + mono.len() / HOP;
            let mut y = vec![0.0; n * 2 * UNITS];
            forward.run(&x, 0..n, &mut y, 0);
            backward.run(&x, (0..n).rev(), &mut y, UNITS);
            x = y;
        }
        x.as_chunks::<{ 2 * UNITS }>()
            .0
            .iter()
            .map(|row| {
                let mut z = [0.0f32; CLASSES];
                z.copy_from_slice(&self.dense_bias);
                add_product(row, &self.dense, &mut z);
                let top = z[0].max(z[1]).max(z[2]);
                let e = z.map(|v| (v - top).exp());
                let sum = e[0] + e[1] + e[2];
                [e[1] / sum, e[2] / sum]
            })
            .collect()
    }
}

impl Lstm {
    #[inline(always)]
    /// Runs the cell over `frames` of `x` and writes its units to column `column` of `y`.
    fn run(&self, x: &[f32], frames: impl Iterator<Item = usize>, y: &mut [f32], column: usize) {
        let inputs = self.kernel.len() / GATES;
        let mut h = [0.0f32; UNITS];
        let mut c = [0.0f32; UNITS];
        for t in frames {
            let mut z = [0.0f32; GATES];
            z.copy_from_slice(&self.bias);
            add_product(&x[t * inputs..(t + 1) * inputs], &self.kernel, &mut z);
            add_product(&h, &self.recurrent, &mut z);
            for j in 0..UNITS {
                let input = sigmoid(z[j] + self.peephole_input[j] * c[j]);
                let forget = sigmoid(z[UNITS + j] + self.peephole_forget[j] * c[j]);
                c[j] = forget * c[j] + input * z[2 * UNITS + j].tanh();
                let output = sigmoid(z[3 * UNITS + j] + self.peephole_output[j] * c[j]);
                h[j] = output * c[j].tanh();
            }
            let at = t * 2 * UNITS + column;
            y[at..at + UNITS].copy_from_slice(&h);
        }
    }
}

/// `z += x · matrix`, `matrix` row-major with `N` columns.
#[inline(always)]
fn add_product<const N: usize>(x: &[f32], matrix: &[f32], z: &mut [f32; N]) {
    for (&value, row) in x.iter().zip(matrix.as_chunks::<N>().0) {
        for (sum, &weight) in z.iter_mut().zip(row) {
            *sum += value * weight;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// The bands of the three filterbanks, one after another.
fn filterbanks() -> &'static [Band] {
    static BANDS: OnceLock<Vec<Band>> = OnceLock::new();
    BANDS.get_or_init(|| {
        let mut rest: &[u8] = include_bytes!("../../../models/madmom/filterbanks.bin");
        let mut bands = Vec::with_capacity(FEATURES / 2);
        while let [a, b, c, d, e, f, g, h, tail @ ..] = rest {
            let first = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
            let (weights, next) = tail.split_at(4 * u32::from_le_bytes([*e, *f, *g, *h]) as usize);
            bands.push(Band {
                first,
                weights: floats(weights).collect(),
            });
            rest = next;
        }
        assert_eq!(
            bands.len(),
            FEATURES / 2,
            "the filterbank file must hold every band"
        );
        bands
    })
}

/// The network's input: frames × [`FEATURES`], row-major.
#[inline(always)]
fn features(mono: &[f32]) -> Vec<f32> {
    let n = 1 + mono.len() / HOP;
    let mut out = vec![0.0f32; n * FEATURES];
    let mut planner = RealFftPlanner::<f32>::new();
    let mut bands = filterbanks();
    let mut column = 0;
    for (size, count, distance) in STFTS {
        let (bank, rest) = bands.split_at(count);
        bands = rest;
        let fft = planner.plan_fft_forward(size);
        let window: Vec<f32> = (0..size)
            .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / size as f64).cos()) as f32)
            .collect();
        let mut frame = fft.make_input_vec();
        let mut spectrum = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        let mut magnitude = vec![0.0f32; size / 2];
        for t in 0..n {
            // The frame is centred on sample t * HOP, zeros outside the signal.
            let start = (t * HOP) as isize - (size / 2) as isize;
            for (i, (value, &w)) in frame.iter_mut().zip(&window).enumerate() {
                let sample = usize::try_from(start + i as isize)
                    .ok()
                    .and_then(|p| mono.get(p));
                *value = sample.map_or(0.0, |&s| s * w);
            }
            fft.process_with_scratch(&mut frame, &mut spectrum, &mut scratch)
                .expect("the buffers come from the plan");
            for (m, bin) in magnitude.iter_mut().zip(&spectrum) {
                *m = bin.norm();
            }
            for (b, band) in bank.iter().enumerate() {
                let sum: f32 = band
                    .weights
                    .iter()
                    .zip(&magnitude[band.first..])
                    .map(|(w, m)| w * m)
                    .sum();
                let level = sum.ln_1p() * std::f32::consts::LOG10_E;
                let at = |t: usize| t * FEATURES + column + b;
                out[at(t)] = level;
                if t >= distance {
                    out[at(t) + count] = (level - out[at(t - distance)]).max(0.0);
                }
            }
        }
        column += 2 * count;
    }
    out
}
