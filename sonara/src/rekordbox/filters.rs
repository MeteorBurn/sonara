//! Signal helpers of the phase check: second-order filters with fused multiply-adds, an
//! 8th-order decimator, and sums in the order the original adds them (eight lanes, then the
//! rest), so results match to the last bit.

/// Second-order section in the reference's transposed form; first order uses `c[0]`, `c[1]`, `c[3]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Filter {
    pub c: [f64; 5],
    pub s: [f64; 2],
}

/// Bilinear prewarp of an angular frequency `w` (rad/s) at rate `sr`.
pub fn prewarp(w: f64, sr: f64) -> f64 {
    (w / (sr + sr)).tan() * (sr + sr)
}

impl Filter {
    pub fn clear(&mut self) {
        self.s = [0.0; 2];
    }

    /// Analogue first-order prototype (b0 + b1 s) / (a0 + a1 s) → digital (bilinear, 1/sr).
    pub fn make1(&mut self, b1: f64, b0: f64, a1: f64, a0: f64, sr: f64) {
        let t = 1.0 / sr;
        let v7 = t * a0;
        let v8 = a1 + a1;
        let v9 = 1.0 / (v7 + v8);
        let v10 = t * b0;
        let v11 = b1 + b1;
        self.c[0] = v9 * (v10 + v11);
        self.c[1] = v9 * (v10 - v11);
        self.c[3] = v9 * (v7 - v8);
    }

    /// Analogue second-order prototype (b2 s² + b1 s + b0) / (a2 s² + a1 s + a0) → digital.
    pub fn make2(&mut self, b2: f64, b1: f64, b0: f64, a2: f64, a1: f64, a0: f64, sr: f64) {
        let v6 = 1.0 / sr;
        let v16 = v6 * v6;
        let v5 = v16 * a0;
        let v6b = v6 + v6;
        let v4 = v6b * a1;
        let v3 = a2 * 4.0;
        let v7 = 1.0 / ((v4 + v3) + v5);
        let v2 = v16 * b0;
        let v1 = v6b * b1;
        let v0 = b2 * 4.0;
        self.c[0] = v7 * ((v1 + v0) + v2);
        self.c[1] = (v7 + v7) * (v2 - v0);
        self.c[2] = v7 * ((v0 - v1) + v2);
        self.c[3] = (v7 + v7) * (v5 - v3);
        self.c[4] = v7 * ((v3 - v4) + v5);
    }

    pub fn filter1_inplace(&mut self, y: &mut [f64]) {
        let (b0, b1, a1) = (self.c[0], self.c[1], self.c[3]);
        accelerated!({
            for yi in y.iter_mut() {
                let xi = *yi;
                let v = xi.mul_add(b0, self.s[0]);
                self.s[0] = xi.mul_add(b1, -(v * a1));
                *yi = v;
            }
        });
    }

    #[inline(always)]
    pub fn step2(&mut self, x: f64) -> f64 {
        let c = &self.c;
        let v = x.mul_add(c[0], self.s[0]);
        let t = x.mul_add(c[1], self.s[1]);
        self.s[0] = (-v).mul_add(c[3], t);
        self.s[1] = x.mul_add(c[2], -(v * c[4]));
        v
    }

    /// Second-order filter over `x` into `y`.
    pub fn filter2(&mut self, x: &[f64], y: &mut [f64]) {
        accelerated!({
            for (xi, yi) in x.iter().zip(y.iter_mut()) {
                *yi = self.step2(*xi);
            }
        });
    }

    pub fn filter2_inplace(&mut self, y: &mut [f64]) {
        accelerated!({
            for yi in y.iter_mut() {
                *yi = self.step2(*yi);
            }
        });
    }
}

/// Four cascaded second-order sections (8th-order Butterworth) and a decimation factor:
/// `SongStructureAnalyze_resample2` (low-pass) and `resample_hpf` (high-pass).
#[derive(Clone, Debug, Default)]
pub struct Decimator {
    sections: [Filter; 4],
    factor: usize,
}

const BUTTER8: [f64; 4] = [
    1.9615705608064609,
    1.6629392246050905,
    1.1111404660392046,
    0.39018064403225666,
];

impl Decimator {
    /// A low-pass at `fc` Hz that keeps every `factor`-th sample.
    pub fn low_pass(fc: f64, sr: f64, factor: usize) -> Decimator {
        let w = prewarp(fc * std::f64::consts::TAU, sr);
        let w2 = w * w;
        let sections = BUTTER8.map(|q| {
            let mut section = Filter::default();
            section.make2(0.0, 0.0, w2, 1.0, w * q, w2, sr);
            section
        });
        Decimator { sections, factor }
    }

    /// Keep only the last value in each group. All four sections retain
    /// their own history and process the trailing incomplete group too.
    pub fn append(&mut self, x: &[f64], out: &mut Vec<f64>) {
        let d = self.factor;
        let [a, b, c, e] = &mut self.sections;
        let mut left = d;
        accelerated!({
            for &value in x {
                let y = e.step2(c.step2(b.step2(a.step2(value))));
                left -= 1;
                if left == 0 {
                    out.push(y);
                    left = d;
                }
            }
        });
    }
}

/// `MatArrayFloat::sum`: eight running sums for arrays of eight or more, then the rest.
pub fn sum8(x: &[f64]) -> f64 {
    let (blocks, rest) = x.as_chunks::<8>();
    let mut a = [0f64; 8];
    for c in blocks {
        for j in 0..8 {
            a[j] += c[j];
        }
    }
    let l0 = a[6] + (a[4] + (a[2] + a[0]));
    let l1 = a[7] + (a[5] + (a[3] + a[1]));
    rest.iter().fold(l0 + l1, |r, v| r + v)
}

/// `MatArrayFloat::square_sum` (fused multiply-adds, eight running sums).
pub fn square_sum8(x: &[f64]) -> f64 {
    square_dev8(x, 0.0)
}

/// Sum of squared deviations from `mean`, in the lanes of [`sum8`], each step a fused
/// multiply-add.
pub fn square_dev8(x: &[f64], mean: f64) -> f64 {
    let (blocks, rest) = x.as_chunks::<8>();
    let mut a = [0f64; 8];
    for c in blocks {
        for j in 0..8 {
            let d = c[j] - mean;
            a[j] = d.mul_add(d, a[j]);
        }
    }
    let l0 = a[6] + (a[4] + (a[2] + a[0]));
    let l1 = a[7] + (a[5] + (a[3] + a[1]));
    rest.iter()
        .fold(l0 + l1, |r, v| (v - mean).mul_add(v - mean, r))
}

/// Value and 0-based index of the first maximum (0.0, 0 for an empty slice).
pub fn max_idx(x: &[f64]) -> (f64, usize) {
    if x.is_empty() {
        return (0.0, 0);
    }
    let mut best = x[0];
    let mut bi = 0;
    for (i, v) in x.iter().enumerate().skip(1) {
        if best < *v {
            bi = i;
        }
        best = best.max(*v);
    }
    (x[bi], bi)
}

pub fn max_val(x: &[f64]) -> f64 {
    max_idx(x).0
}

/// Value and index of the first minimum.
pub fn min_idx(x: &[f64]) -> (f64, usize) {
    if x.is_empty() {
        return (0.0, 0);
    }
    let mut best = x[0];
    let mut bi = 0;
    for (i, v) in x.iter().enumerate().skip(1) {
        if *v < best {
            bi = i;
        }
        best = v.min(best);
    }
    (x[bi], bi)
}

pub fn min_val(x: &[f64]) -> f64 {
    min_idx(x).0
}

#[inline]
pub fn at0(x: &[f64], i: i64) -> f64 {
    if i >= 0 && (i as usize) < x.len() {
        x[i as usize]
    } else {
        0.0
    }
}

/// A window of `len` elements from 0-based `start`, clipped to the slice.
#[inline]
pub fn win(x: &[f64], start: i64, len: i64) -> &[f64] {
    let a = start.clamp(0, x.len() as i64) as usize;
    let b = (start + len).clamp(a as i64, x.len() as i64) as usize;
    &x[a..b]
}
