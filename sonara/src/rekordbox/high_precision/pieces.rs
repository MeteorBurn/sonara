//! The network over a whole track whose tempo may change.
//!
//! 1. The track is cut into whole minutes, then the last minute and the rest (split in two
//!    halves when the rest is shorter than 30 s); each piece is decoded by the DBN on its own and
//!    the pieces are joined ([`network_beats`]).
//! 2. The beat list is repaired at every seam between pieces and at single gaps
//!    ([`seam_repair`]).

use super::dbn::Dbn;
use super::network::Network;

/// `v84 = (float)sr * 0.0013605f` (60 / 44100): the start of whole minute `i` in the network's
/// time base (seconds at 44.1 kHz) is `v84 * i`.
const MINUTE_44K: f32 = f32::from_bits(0x3ab2544a);
/// `(float)start * 0.000022676f` (1 / 44100): the start of the last two pieces.
const SAMPLE_44K: f32 = f32::from_bits(0x37be37c6);

/// The pieces the PCM version cuts `n` frames into: (start, length) in frames, and whether the
/// piece is joined at the beat nearest to the previous piece's last beat (the last two pieces)
/// or appended whole (the whole minutes before them).
pub fn pieces(n: i64, sr: i64) -> Vec<(i64, i64, bool)> {
    let a5 = sr as i32;
    let a6 = n as i32;
    let v76 = 60 * a5;
    let v77 = a6 / v76;
    let mut out = vec![];
    let (v82, v350, v351, len_a6);
    if v77 <= 0 {
        v82 = 0;
        v350 = a6;
        v351 = 0;
        len_a6 = a6;
    } else {
        let v357 = v77 - 1;
        let v78 = v77 * v76;
        let v79 = a6 - v77 * v76;
        let v80 = (a6 - v357 * v76) / 2;
        v351 = v357 * v76;
        let v81 = v79 >= 1 && v79 < 30 * a5;
        v82 = if v81 {
            a6 - (v80 + v357 * v76)
        } else {
            a6 - v77 * v76
        };
        v350 = if v81 { v80 + v357 * v76 } else { v78 };
        len_a6 = if v81 { v80 } else { 60 * a5 };
        for i in 0..v357 {
            out.push(((i * v76) as i64, v76 as i64, false));
        }
    }
    if len_a6 >= 1 {
        out.push((v351 as i64, len_a6 as i64, true));
    }
    if v82 >= 1 {
        out.push((v350 as i64, v82 as i64, true));
    }
    out
}

/// `madmom::analyze` (PCM version) with the tempo-change flag: the network's beats (time in
/// seconds at 44.1 kHz, beat number) over `len` frames of the stereo `samples`.
pub fn network_beats(
    network: &Network,
    dbn: &Dbn,
    samples: &[f32],
    sr: u32,
    len: usize,
) -> Vec<(f32, i32)> {
    let n = len as i64;
    let a5 = sr as i32;
    let v84 = (a5 as f32) * MINUTE_44K;
    let mut acc: Vec<(f32, i32)> = vec![];
    let mut minute = 0i32;
    for (start, plen, nearest) in pieces(n, sr as i64) {
        let (s, l) = (start as usize, plen as usize);
        let mono = super::mono(samples, s, l);
        let act = network.activations(&mono);
        let mut beats = dbn.track(&act);
        if !nearest {
            // whole minutes: offset by v84 * i, appended as they are
            let off = v84 * minute as f32;
            minute += 1;
            for b in beats.iter_mut() {
                b.0 += off;
            }
            acc.extend(beats);
            continue;
        }
        if start < 1 {
            // the first piece (tracks under two minutes): the result as it is
            acc = beats;
            continue;
        }
        let rows = beats.len();
        if rows < 1 {
            continue;
        }
        let off = (start as i32 as f32) * SAMPLE_44K;
        for b in beats.iter_mut() {
            b.0 += off;
        }
        // `size` of the joined array is rows * 2: more than one value means at least one row
        if !acc.is_empty() {
            let last = acc[acc.len() - 1].0;
            let mut v248 = rows as i64 - 1;
            if rows < 2 || (last - beats[0].0).abs() <= (last - beats[1].0).abs() {
                v248 = 0;
            } else {
                let mut v266 = (last - beats[1].0).abs();
                let mut k = 0usize;
                while rows - 2 != k {
                    let v270 = (last - beats[k + 2].0).abs();
                    k += 1;
                    let stop = v266 <= v270;
                    v266 = v270;
                    if stop {
                        v248 = k as i64;
                        break;
                    }
                }
            }
            if v248 + 1 >= rows as i64 {
                continue;
            }
            acc.extend_from_slice(&beats[(v248 + 1) as usize..]);
        } else {
            acc.extend(beats);
        }
    }
    acc
}

const EPS: f32 = f32::from_bits(0x34000000);

/// One seam: the first beat at or after `seam` (seconds) and its neighbours. Beats missing at
/// the seam (one interval 1.35-3.5 times the one before, the next 0.25-0.75 times it) are
/// filled in evenly, a missing beat right after it likewise, a beat closer than 0.3 intervals
/// to the one before it is removed.
fn repair_at(b: &mut Vec<(f32, i32)>, seam: f32) {
    if b.is_empty() {
        return;
    }
    let count = b.len();
    let v105 = count.max(1);
    let mut v104 = 0usize;
    while b[v104].0 < seam {
        v104 += 1;
        if v105 == v104 {
            return;
        }
    }
    if v104 < 2 || count <= v104 + 1 {
        return;
    }
    let v111 = b[v104 - 1].0;
    let v112 = b[v104].0;
    let v113 = b[v104 + 1].0;
    let v114 = v111 - b[v104 - 2].0;
    let v115 = v112 - v111;
    let v116 = if v114 <= EPS { 0.0 } else { v115 / v114 };
    let v117 = if v115 <= EPS {
        0.0
    } else {
        (v113 - v112) / v115
    };
    let v118 = (v116 + 0.5) as i32;
    if v118 >= 2 && v116 >= 1.35 && v116 <= 3.5 && v117 >= 0.25 && v117 <= 0.75 {
        let inv = 1.0f32 / v118 as f32;
        for j in 1..v118 {
            b.insert(
                v104 + (j - 1) as usize,
                ((v115 * j as f32).mul_add(inv, v111), 1),
            );
        }
        return;
    }
    let v123 = (v117 + 0.5) as i32;
    if v123 >= 2 && v116 >= 0.9 && v116 <= 1.1 && v117 >= 1.35 && v117 <= 3.5 {
        let v127 = v113 - v112;
        let inv = 1.0f32 / v123 as f32;
        for k in 1..v123 {
            b.insert(v104 + k as usize, ((v127 * k as f32).mul_add(inv, v112), 1));
        }
        return;
    }
    if v116 >= 0.3 {
        if v117 >= 0.3 {
            return;
        }
        b.remove(v104 + 1);
    } else {
        b.remove(v104);
    }
}

/// Repairs the seams between the network's pieces (every whole minute but the last, then the
/// start of the last piece), then splits single intervals more than 1.8 times both neighbours
/// (or, for the last pair, the one before) evenly. `n` = frames analysed, `sr` = the analysis
/// rate. Times are seconds at 44.1 kHz (after `scale_times`).
pub fn seam_repair(b: &mut Vec<(f32, i32)>, n: i64, sr: i32) {
    let v302 = sr;
    let m = 60 * v302;
    let v91 = (n as u64 / m as i64 as u64) as i32;
    let (mut v90, v93) = if v91 > 0 {
        (m, (v91 - 1).wrapping_mul(m))
    } else {
        (n as i32, 0)
    };
    let v94 = (n as i32).wrapping_sub(v90.wrapping_add(v93));
    if v94 < 30 * v302 && v94 > 0 && v91 > 0 {
        v90 = ((n - v93 as i64) as u64 >> 1) as i32;
    }
    let v301 = v90;
    if v91 > 1 {
        for i in 0..(v91 - 1) {
            repair_at(b, (i + 1) as f32 * 60.0);
        }
    }
    if v301 >= 1 {
        repair_at(b, v301.wrapping_add(v93) as f32 / v302 as f32);
    }
    // Single long intervals, over the indices the list had before this pass
    let v236 = b.len() as i32;
    if v236 > 2 {
        let v237 = v236 - 1;
        let v238 = v236 - 2;
        let mut v240 = 1i32;
        loop {
            let i = v240 as usize;
            let v248 = b[i - 1].0;
            let v249 = b[i].0;
            let v250 = v240 + 1;
            if v240 >= v238 {
                let v257 = v249 - v248;
                if v257 > EPS {
                    let v258 = b[i + 1].0 - v249;
                    let v259 = v258 / v257;
                    let v260 = (v259 + 0.5) as i32;
                    if !(v260 < 1 || v259 <= 1.8) && v260 >= 2 {
                        let inv = 1.0f32 / v260 as f32;
                        for ii in 2..=v260 {
                            b.insert(
                                i + (ii - 1) as usize,
                                ((v258 * (ii - 1) as f32).mul_add(inv, v249), 1),
                            );
                        }
                    }
                }
            } else {
                let v251 = b[i + 1].0;
                let v252 = v249 - v248;
                let v254 = v251 - v249;
                let v255 = if v252 > EPS { v254 / v252 } else { 0.0 };
                let v256 = b[i + 2].0 - v251;
                let v253 = if v256 > EPS { v254 / v256 } else { 0.0 };
                let v241 = (v255 + 0.5) as i32;
                if v241 >= 1 && (v253 + 0.5) as i32 >= 1 && v255 > 1.8 && v253 > 1.8 && v241 >= 2 {
                    let inv = 1.0f32 / v241 as f32;
                    for jj in 2..=v241 {
                        b.insert(
                            i + (jj - 1) as usize,
                            ((v254 * (jj - 1) as f32).mul_add(inv, v249), 1),
                        );
                    }
                }
            }
            v240 = v250;
            if v250 == v237 {
                break;
            }
        }
    }
}
