//! What the phase check ([`phase`](super::phase)) reads from the decimated first 210 seconds:
//! a sixteenth-note onset pattern per bar and the snare candidates.

use super::filters::{at0, max_idx, max_val, min_val, prewarp, Filter};

/// `BeatsSamplesCalc`: 1-based sample index of each beat at rate `sr`.
pub fn beats_samples(n: usize, sr: f64, bpm: f64, first_ms: i32) -> Vec<i32> {
    let per = sr * 60.0 / bpm;
    let first = ((sr * 0.001).mul_add(first_ms as f64, 0.5)) as i32;
    let count = ((n as i32 - first) as f64 / per) as i32;
    let mut v: Vec<i32> = (0..count.max(0))
        .map(|i| per.mul_add(i as f64, first as f64 + 1.5) as i32)
        .collect();
    if let Some(l) = v.last_mut() {
        if *l > n as i32 {
            *l = n as i32;
        }
    }
    v
}

/// State of `RhythmPatternAnalyze`.
#[derive(Clone, Debug, Default)]
pub struct RhythmState {
    pub last: f64,
    pub shift: i32,
    pub peak: f64,
    pub mode: i32,
    pub lp: [Filter; 4],
    pub env: Filter,
}

impl RhythmState {
    /// `RhythmPatternAnalyze_init(p0, p1, p2, sr)`.
    pub fn init(&mut self, last: f64, shift: i32, peak: f64, sr: f64) {
        self.last = last;
        self.shift = shift;
        self.peak = peak;
        let w = prewarp(1256.6370614359173, sr);
        self.mode = 0;
        let near = |a: f64, lo: f64, hi: f64| a > lo && a < hi;
        if near(sr, 5512.49, 5512.51) || near(sr, 5999.99, 6000.01) || near(sr, 3999.99, 4000.01) {
            self.mode = 4;
            self.lp[0].make2(0.0, 0.0, w * w, 1.0, w * 1.8477590650225735, w * w, sr);
            self.lp[0].clear();
            self.lp[2] = self.lp[0];
            self.lp[2].clear();
            self.lp[1].make2(0.0, 0.0, w * w, 1.0, w * 0.76536686473017967, w * w, sr);
            self.lp[1].clear();
            self.lp[3] = self.lp[1];
            self.lp[3].clear();
        } else if near(sr, 1378.115, 1378.135)
            || near(sr, 1499.99, 1500.01)
            || near(sr, 999.99, 1000.01)
        {
            self.mode = 2;
            self.lp[0].make2(
                0.0,
                0.0,
                w * w,
                1.0,
                w * std::f64::consts::SQRT_2,
                w * w,
                sr,
            );
            self.lp[0].clear();
        }
        let w2 = prewarp(62.831853071795862, sr);
        let r = if sr == 0.0 { 5512.5 } else { sr };
        self.env.make2(
            0.0,
            0.0,
            w2 * w2,
            1.0,
            w2 * std::f64::consts::SQRT_2,
            w2 * w2,
            r,
        );
        self.env.clear();
    }
}

/// `RhythmPatternAnalyze`: per bar, which of its 16 sixteenth-note positions has an onset
/// (low-passed 200 Hz envelope rises), after aligning the grid to the strongest onsets.
/// Returns None where the reference fails.
pub fn rhythm_pattern(
    st: &mut RhythmState,
    x: &[f64],
    bpm: f64,
    first_ms: i32,
    p3: i32,
    sr: f64,
    p5: i32,
) -> Option<Vec<u8>> {
    let v15 = sr * 60.0 / bpm + 0.5;
    let v16 = v15 as i32;
    if v16 == 0 {
        return None;
    }
    let n = x.len() as i32;
    let v178 = ((first_ms as f64 * 0.001).mul_add(sr, 0.5)) as i32;
    let v176 = (p3 - 1) * v16;
    let v18 = v176 + v178;
    let v19 = (n - v18) / v16;
    let v20 = if v19 >= 0 { v19 } else { v19 + 3 };
    let v22 = if p5 < 2 {
        f64::from_bits(0x3F1A36E2EB1C432D)
    } else {
        st.peak
    };
    let v181 = st.shift;
    let mut v23 = vec![0f64; n as usize];
    match st.mode {
        2 => st.lp[0].filter2(x, &mut v23),
        4 => {
            st.lp[0].filter2(x, &mut v23);
            st.lp[1].filter2_inplace(&mut v23);
            st.lp[2].filter2_inplace(&mut v23);
            st.lp[3].filter2_inplace(&mut v23);
        }
        _ => {}
    }
    for v in v23.iter_mut() {
        *v = v.abs();
    }
    st.env.filter2_inplace(&mut v23);
    let v25 = v15.trunc();
    let v26 = v20 >> 2;
    let v172 = v25 * 4.0;
    let v27 = (v25 * 4.0) as i32;
    let v28 = (v18 + v26 * v27 > n) as i32;
    let v29 = v26 - v28;
    if v29 <= 0 {
        st.last = at0(&v23, n as i64 - 1);
        st.shift = v181;
        st.peak = v22;
        return Some(vec![0u8; 1]);
    }
    let mut out = vec![0u8; 16 * v29 as usize];
    let v171 = v25 * 0.25;
    let v173 = (v25 * 0.25 + 0.5) as i32;
    let v30 = v18 + 1;
    let mut v62 = 0i32;
    if v29 >= 2 {
        // Search the strongest onsets for the grid offset.
        let v31 = v29 - 1;
        let v32 = v31 * v27;
        let s0 = (v18 + v27) as usize;
        let mut v184: Vec<f64> = v23.get(s0..s0 + v32 as usize)?.to_vec();
        let v185 = v184.len() as i32;
        let mut idx = [0i32; 8];
        let mut v162 = 0i32;
        let mut v34 = 0i32;
        let v153 = (5 * v16) / 4;
        let mut v36 = 0.0f64;
        let mut found = false;
        let mut v40 = 0;
        let a = |i: i32| at0(&v23, i as i64);
        'outer: for v33 in 0..8usize {
            if v33 != 0 {
                let v37 = idx[v33 - 1];
                if v37 <= v185 && v37 >= 1 {
                    v184[v37 as usize - 1] = 0.0;
                }
            }
            let (mut v38, mi) = max_idx(&v184);
            idx[v33] = mi as i32 + 1;
            let v39 = if v172 == 0.0 {
                0xFFFF
            } else {
                (idx[v33] as f64 * 0.25 * (1.0 / v25)) as i32
            };
            v40 = v27 + v27 * v39;
            let v41 = if v40 + v18 < n { v40 + v18 } else { n };
            let v42 = v40 + v18;
            let v43 = a(v41 - 1);
            if v43 <= v38 * 0.2 || v40 >= v185 - v27 {
                continue;
            }
            let v186_start = v18 - 1 + v40;
            let v186_len = v27 + 1;
            let v45 = a(v42);
            let v46 = a(v42 + 1);
            let mut brk: Option<(i32, i32)> = None; // (v49, v50)
            if v43 <= v45 {
                if v45 > v46 || v46 > a(v42 + 2) {
                    continue;
                }
                let mut v49 = 0i32;
                while v49 < v173 {
                    let v50 = v49 + 1;
                    if a(v42 + 1 + v49) - a(v42 + v49) < 0.0 {
                        brk = Some((v49, v50));
                        break;
                    }
                    v49 += 1;
                }
            } else {
                if v45 <= v46 || v46 <= a(v42 + 2) {
                    continue;
                }
                let mut v47 = 0i32;
                if v173 >= 1 {
                    loop {
                        if a(v42 + v47 - 3) - a(v42 + v47 - 2) < 0.0 {
                            brk = Some((-v47, 1 - v47));
                            break;
                        }
                        v47 -= 1;
                        if -v173 == v47 {
                            break;
                        }
                    }
                }
            }
            if let Some((v49, v50)) = brk {
                let v51 = if v43 > v45 { !v49 } else { v50 };
                v34 = v51 + v40;
                v36 = a(v18 - 1 + v51 + v40);
            }
            if v36 > v38 * 0.595662 {
                let w = super::filters::win(&v23, v186_start as i64, v186_len as i64);
                let v52 = min_val(w);
                if 5 * v16 >= 4 {
                    let mut v53 = false;
                    let mut v54 = 0i32;
                    let v55 = (v52 + v38) * 0.5;
                    let mut v56 = -1i32;
                    let mut v57 = v153;
                    let mut v58 = v178 + v176 - 2;
                    let mut v59 = v178 + v176 - 3;
                    let lim = (v25 * 0.0625) as i32;
                    loop {
                        let mut stop = false;
                        if !v53 {
                            let v60 = a(v34 + v58);
                            if a(v34 + v59) >= v60 && v60 < v55 {
                                v162 = v34 + v56;
                                v53 = true;
                                v38 = v60;
                            } else {
                                v53 = false;
                            }
                        } else if a(v34 + v58) <= v38 * 1.12 {
                            v54 += 1;
                            if v54 < lim {
                                v53 = true;
                            } else {
                                stop = true;
                            }
                        } else {
                            v54 = 0;
                            v53 = false;
                        }
                        if stop {
                            if v38 == 0.0 {
                                break 'outer;
                            }
                            if v36 > v38 * 2.11 {
                                found = true;
                                break 'outer;
                            }
                            continue 'outer;
                        }
                        v59 -= 1;
                        v58 -= 1;
                        v56 -= 1;
                        v57 -= 1;
                        if v57 == 0 {
                            continue 'outer;
                        }
                    }
                }
            }
        }
        if found {
            let t = (v40 as f64 + 0.5 - v162 as f64) as i32;
            v62 = if v30 >= t { t } else { v18 + 1 };
        }
    }
    let v65 = v18 + v19 * v16;
    st.shift = v62;
    let v66 = if p5 <= 1 { v62 } else { v181 };
    for i in (1..v23.len()).rev() {
        v23[i] -= v23[i - 1];
    }
    let v69 = v65 - v30;
    if !v23.is_empty() {
        v23[0] -= st.last;
    }
    let nn = v23.len() as i32;
    if v30 > v66 && v65 - v66 <= nn {
        let s = (v30 - v66 - 1) as usize;
        let len = (v69 + 1).max(0) as usize;
        v23 = v23.get(s..s + len)?.to_vec();
    } else {
        let v71 = v65 - v66 - 1;
        if !(v71 > nn || v30 >= v66) {
            let v187: Vec<f64> = v23[..v71.max(0) as usize].to_vec();
            if nn < v69 {
                v23 = vec![0.0; v69 as usize];
            }
            let z = (v66 - v18).max(0) as usize;
            for v in v23.iter_mut().take(z) {
                *v = 0.0;
            }
            for (k, v) in v187.iter().enumerate() {
                if let Some(d) = v23.get_mut(z + k) {
                    *d = *v;
                }
            }
        }
    }
    // Per bar, up to six strongest of the 16 sixteenth-note maxima become onsets.
    let mut v167 = 0.0001f64;
    let v168 = v25 * 0.75;
    let v170 = v25 * 0.5;
    let v155 = v25 + v25;
    let v156 = v25;
    let v154 = v25 * 3.0;
    let m =
        |p: f64| -> f64 { max_val(super::filters::win(&v23, p as i32 as i64 - 1, v173 as i64)) };
    for v79 in 0..v29 {
        let v85 = v172.mul_add(v79 as f64, 1.0);
        let v86 = v85 + v156;
        let v87 = v85 + v155;
        let v92 = v85 + v154;
        let mut v = [
            m(v85),
            m(v85 + v171),
            m(v85 + v170),
            m(v85 + v168),
            m(v86),
            m(v86 + v171),
            m(v86 + v170),
            m(v86 + v168),
            m(v87),
            m(v87 + v171),
            m(v87 + v170),
            m(v87 + v168),
            m(v92),
            m(v92 + v171),
            m(v92 + v170),
            m(v92 + v168),
        ];
        let mut v128 = 0.0;
        for it in 0..6 {
            let mut mx = v[0];
            let mut arg = 0usize;
            for (j, x) in v.iter().enumerate().skip(1) {
                if mx < *x {
                    arg = j;
                }
                mx = mx.max(*x);
            }
            if it == 0 {
                v128 = mx;
            }
            if mx > 0.0001 && mx > v128 * 0.596 && mx > v167 * 0.178 {
                out[arg + 16 * v79 as usize] = 1;
                v[arg] = 0.0;
            }
        }
        v167 = v167.max(v128);
    }
    st.peak = v167;
    Some(out)
}

/// `DetectSnarePositionsFilter`: 300 Hz high-pass (8th order), rectified, 5 Hz
/// envelope, first difference.
pub fn snare_filter(x: &[f64], sr: f64) -> Vec<f64> {
    let sr = if sr == 0.0 { 5512.5 } else { sr };
    let w = prewarp(1884.9555921538758, sr);
    let mut f = [Filter::default(); 4];
    f[0].make2(1.0, 0.0, 0.0, 1.0, w * 1.8477590650225735, w * w, sr);
    f[0].clear();
    f[2] = f[0];
    f[1].make2(1.0, 0.0, 0.0, 1.0, w * 0.76536686473017967, w * w, sr);
    f[1].clear();
    f[3] = f[1];
    let w1 = prewarp(31.415926535897931, sr);
    let mut e = Filter::default();
    e.make1(0.0, w1, 1.0, w1, sr);
    e.clear();
    let mut y = vec![0f64; x.len()];
    f[0].filter2(x, &mut y);
    f[1].filter2_inplace(&mut y);
    f[2].filter2_inplace(&mut y);
    f[3].filter2_inplace(&mut y);
    for v in y.iter_mut() {
        *v = v.abs();
    }
    e.filter1_inplace(&mut y);
    for i in (1..y.len()).rev() {
        y[i] -= y[i - 1];
    }
    if let Some(v) = y.first_mut() {
        *v = 0.0;
    }
    y
}

/// One bar of the snare envelope sorted by level (descending, stable) with the 1-based sample
/// offsets in the bar (what `DetectSnarePositions` leaves in its per-bar arrays).
pub struct SortedBar {
    pub val: Vec<f64>,
    pub idx: Vec<i32>,
}

pub fn sorted_bars(env: &[f64], beats: &[i32]) -> Option<Vec<SortedBar>> {
    let nb = beats.len() / 8;
    let mut out = Vec::with_capacity(nb);
    for k in 0..nb {
        let s = beats[4 * k];
        let e = *beats.get(4 * k + 4)?;
        let len = e - s;
        if len <= 0 {
            return None;
        }
        let w = super::filters::win(env, s as i64 - 1, len as i64);
        let mut p: Vec<(f64, i32)> = w
            .iter()
            .enumerate()
            .map(|(i, v)| (*v, i as i32 + 1))
            .collect();
        p.sort_by(|a, b| {
            if a.0 > b.0 {
                std::cmp::Ordering::Less
            } else if b.0 > a.0 {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        out.push(SortedBar {
            val: p.iter().map(|x| x.0).collect(),
            idx: p.iter().map(|x| x.1).collect(),
        });
    }
    Some(out)
}
