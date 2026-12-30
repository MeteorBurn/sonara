//! Frequency interval utilities.
//!
//! Interval frequency generation — interval_frequencies,
//! pythagorean_intervals, plimit_intervals.

use ndarray::Array1;

use crate::core::constantq::VqtIntervals;
use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Generate frequencies from just intonation intervals.
///
/// - `n_bins`: Number of frequency bins
/// - `fmin`: Minimum frequency (Hz)
/// - `intervals`: Frequency ratios relative to the root
/// - `bins_per_octave`: How many intervals per octave
pub fn interval_frequencies(
    n_bins: usize,
    fmin: Float,
    intervals: &[Float],
    bins_per_octave: usize,
) -> Array1<Float> {
    Array1::from_shape_fn(n_bins, |i| {
        let octave = i / bins_per_octave;
        let degree = i % bins_per_octave;
        let interval = if degree < intervals.len() {
            intervals[degree]
        } else {
            1.0
        };
        fmin * 2.0_f32.powi(octave as i32) * interval
    })
}

/// Generate Pythagorean (3-limit) just intonation intervals in `f64`.
pub(crate) fn pythagorean_intervals_f64(bins_per_octave: usize) -> Vec<f64> {
    // One fifth up or down at a time, folded to [1, 2) after each step: a far
    // power of 3/2 would leave the range of the number type.
    let up = |ratio: &f64| {
        let next = ratio * 1.5;
        Some(if next >= 2.0 { next / 2.0 } else { next })
    };
    let down = |ratio: &f64| {
        let next = ratio / 1.5;
        Some(if next < 1.0 { next * 2.0 } else { next })
    };
    let n_down = bins_per_octave.saturating_sub(1) / 2;
    let mut intervals: Vec<f64> = std::iter::successors(Some(1.0), up)
        .take(bins_per_octave - n_down)
        .chain(std::iter::successors(Some(1.0), down).skip(1).take(n_down))
        .collect();
    intervals.sort_by(f64::total_cmp);
    intervals
}

/// Generate Pythagorean (3-limit) just intonation intervals.
///
/// Returns ratios for one octave, built from the circle of fifths.
pub fn pythagorean_intervals(bins_per_octave: usize) -> Array1<Float> {
    let mut intervals: Vec<Float> = pythagorean_intervals_f64(bins_per_octave)
        .into_iter()
        .map(|ratio| ratio as Float)
        .collect();
    intervals.sort_by(Float::total_cmp);
    Array1::from_vec(intervals)
}

/// Generate p-limit just intonation intervals in `f64`.
pub(crate) fn plimit_intervals_f64(p: usize, bins_per_octave: usize) -> Vec<f64> {
    let primes: Vec<usize> = sieve_primes(p)
        .into_iter()
        .filter(|&prime| prime > 2)
        .collect();
    let logs: Vec<f64> = primes.iter().map(|&prime| (prime as f64).log2()).collect();
    // A ratio is its exponents of the primes; its octave follows from them.
    let pitch = |ratio: &[i32]| {
        ratio
            .iter()
            .zip(&logs)
            .map(|(&e, log)| f64::from(e) * log)
            .sum::<f64>()
    };
    let weigh = |steps: &[i32]| {
        steps
            .iter()
            .zip(&logs)
            .map(|(&n, log)| f64::from(n.abs()) * log)
            .sum::<f64>()
    };
    let log_product = |ratio: &[i32]| weigh(ratio) + pitch(ratio).floor().abs();

    let mut chosen: Vec<Vec<i32>> = Vec::new();
    // Candidates with their distances to all chosen ratios, summed per prime: whole numbers, so
    // that equal sums are equal.
    let mut candidates: Vec<(Vec<i32>, Vec<i32>)> =
        vec![(vec![0; primes.len()], vec![0; primes.len()])];
    while chosen.len() < bins_per_octave && !candidates.is_empty() {
        let best = (0..candidates.len())
            .min_by(|&i, &j| {
                let ((a, sum_a), (b, sum_b)) = (&candidates[i], &candidates[j]);
                if sum_a == sum_b {
                    log_product(a).total_cmp(&log_product(b))
                } else {
                    weigh(sum_a).total_cmp(&weigh(sum_b))
                }
            })
            .expect("candidates is non-empty");
        let (ratio, _) = candidates.swap_remove(best);
        for (other, sums) in &mut candidates {
            for ((sum, a), b) in sums.iter_mut().zip(other).zip(&ratio) {
                *sum += (*a - b).abs();
            }
        }
        chosen.push(ratio.clone());
        for i in 0..primes.len() {
            for step in [-1, 1] {
                let mut next = ratio.clone();
                next[i] += step;
                if !chosen.contains(&next) && candidates.iter().all(|(other, _)| *other != next) {
                    let sums = (0..primes.len())
                        .map(|k| chosen.iter().map(|c| (c[k] - next[k]).abs()).sum())
                        .collect();
                    candidates.push((next, sums));
                }
            }
        }
    }

    let mut intervals: Vec<f64> = chosen
        .iter()
        .map(|ratio| pitch(ratio).rem_euclid(1.0).exp2())
        .collect();
    intervals.sort_by(f64::total_cmp);
    intervals
}

/// Generate p-limit just intonation intervals.
///
/// `p` is the prime limit (e.g., 5 for 5-limit, 7 for 7-limit). Returns `bins_per_octave` ratios
/// from 1 to below 2, sorted; only 1 for a limit below 3.
///
/// The scale grows from 1/1 by the crystal growth of Tenney: next comes the ratio one step of one
/// prime away from a chosen one that has the smallest sum of harmonic distances to all chosen ones.
/// The prime 2, the octave, does not count. Of equal sums the simpler ratio wins, the one with the
/// smaller product of numerator and denominator (Sabat 2008).
pub fn plimit_intervals(p: usize, bins_per_octave: usize) -> Array1<Float> {
    let mut intervals: Vec<Float> = plimit_intervals_f64(p, bins_per_octave)
        .into_iter()
        .map(|ratio| ratio as Float)
        .collect();
    intervals.sort_by(Float::total_cmp);
    Array1::from_vec(intervals)
}

/// Generate `n_bins` musical pitch center frequencies in `f64` for a named interval system or
/// custom ratios in `[1, 2)` with optional fractional-bin `tuning`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `n_bins == 0`, `bins_per_octave == 0`,
/// `fmin <= 0` or non-finite, `tuning` is non-finite, or custom interval ratios are empty,
/// wrong length, non-finite, outside `[1, 2)`, or not strictly ascending.
pub(crate) fn interval_frequencies_f64(
    n_bins: usize,
    fmin: f64,
    intervals: VqtIntervals<'_>,
    bins_per_octave: usize,
    tuning: f64,
) -> Result<Vec<f64>> {
    if n_bins == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_bins",
            reason: "must be > 0".into(),
        });
    }
    if bins_per_octave == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "bins_per_octave",
            reason: "must be > 0".into(),
        });
    }
    if !fmin.is_finite() || fmin <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "fmin",
            reason: format!("must be finite and > 0, got {fmin}"),
        });
    }
    if !tuning.is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "tuning",
            reason: format!("must be finite, got {tuning}"),
        });
    }

    let b = bins_per_octave as f64;
    if let VqtIntervals::Equal = intervals {
        return Ok((0..n_bins)
            .map(|k| fmin * ((k as f64 + tuning) / b).exp2())
            .collect());
    }

    let ratios: Vec<f64> = match intervals {
        VqtIntervals::Equal => unreachable!(),
        VqtIntervals::Pythagorean => pythagorean_intervals_f64(bins_per_octave),
        VqtIntervals::Ji3 => plimit_intervals_f64(3, bins_per_octave),
        VqtIntervals::Ji5 => plimit_intervals_f64(5, bins_per_octave),
        VqtIntervals::Ji7 => plimit_intervals_f64(7, bins_per_octave),
        VqtIntervals::Custom(slice) => {
            if slice.is_empty() {
                return Err(SonaraError::InvalidParameter {
                    param: "intervals",
                    reason: "custom interval ratios must not be empty".into(),
                });
            }
            if slice.len() != bins_per_octave {
                return Err(SonaraError::InvalidParameter {
                    param: "intervals",
                    reason: format!(
                        "custom interval ratio count ({}) must match bins_per_octave ({bins_per_octave})",
                        slice.len()
                    ),
                });
            }
            slice.iter().map(|&r| f64::from(r)).collect()
        }
    };

    if ratios.len() != bins_per_octave {
        return Err(SonaraError::InvalidParameter {
            param: "intervals",
            reason: format!(
                "interval table produced {} ratios, expected {bins_per_octave}",
                ratios.len()
            ),
        });
    }
    for (i, &r) in ratios.iter().enumerate() {
        if !r.is_finite() || !(1.0..2.0).contains(&r) {
            return Err(SonaraError::InvalidParameter {
                param: "intervals",
                reason: format!("ratio[{i}] must be finite and in [1, 2), got {r}"),
            });
        }
        if i > 0 && r <= ratios[i - 1] {
            return Err(SonaraError::InvalidParameter {
                param: "intervals",
                reason: format!(
                    "ratios must be strictly ascending, got {} after {}",
                    r,
                    ratios[i - 1]
                ),
            });
        }
    }

    let fmin_tuned = fmin * (tuning / b).exp2();
    let mut freqs = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        let octave = (k / bins_per_octave) as i32;
        let degree = k % bins_per_octave;
        freqs.push(fmin_tuned * 2.0_f64.powi(octave) * ratios[degree]);
    }
    Ok(freqs)
}

fn sieve_primes(limit: usize) -> Vec<usize> {
    let mut primes = Vec::new();
    for n in 2..=limit {
        if primes.iter().all(|&p| n % p != 0) {
            primes.push(n);
        }
    }
    primes
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_pythagorean_12() {
        let intervals = pythagorean_intervals(12);
        assert_eq!(intervals.len(), 12);
        // First should be 1.0 (unison)
        assert_abs_diff_eq!(intervals[0], 1.0, epsilon = 1e-5);
        // All should be in [1, 2)
        for &v in intervals.iter() {
            assert!((1.0..2.0).contains(&v));
        }
        // Should contain the perfect fifth 3/2 = 1.5
        assert!(intervals.iter().any(|&v| (v - 1.5).abs() < 1e-10));
    }

    /// Tenney's Figure 15, its 3-limit counterpart, and the just major scale.
    #[test]
    fn plimit_intervals_grow_the_published_scales() {
        let scale =
            |fractions: &[(Float, Float)]| fractions.iter().map(|(a, b)| a / b).collect::<Vec<_>>();
        let five = [
            (1.0, 1.0),
            (16.0, 15.0),
            (9.0, 8.0),
            (6.0, 5.0),
            (5.0, 4.0),
            (4.0, 3.0),
            (45.0, 32.0),
            (3.0, 2.0),
            (8.0, 5.0),
            (5.0, 3.0),
            (9.0, 5.0),
            (15.0, 8.0),
        ];
        let three = [
            (1.0, 1.0),
            (256.0, 243.0),
            (9.0, 8.0),
            (32.0, 27.0),
            (81.0, 64.0),
            (4.0, 3.0),
            (729.0, 512.0),
            (3.0, 2.0),
            (128.0, 81.0),
            (27.0, 16.0),
            (16.0, 9.0),
            (243.0, 128.0),
        ];
        let major = [
            (1.0, 1.0),
            (9.0, 8.0),
            (5.0, 4.0),
            (4.0, 3.0),
            (3.0, 2.0),
            (5.0, 3.0),
            (15.0, 8.0),
        ];
        for (p, expected) in [
            (5, scale(&five)),
            (3, scale(&three)),
            (5, scale(&major)),
            (2, vec![1.0]),
        ] {
            let got = plimit_intervals(p, if p == 2 { 12 } else { expected.len() });
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(&expected) {
                assert_abs_diff_eq!(*g, *e, epsilon = 2.0 * Float::EPSILON);
            }
        }
    }

    #[test]
    fn test_plimit_5() {
        // plimit_intervals(primes=[3, 5], bins_per_octave=7)
        // Expected: [1.0, 1.125, 1.25, 1.333, 1.5, 1.667, 1.875]
        let intervals = plimit_intervals(5, 7);
        assert_eq!(intervals.len(), 7);
        // All should be in [1, 2)
        for &v in intervals.iter() {
            assert!((0.99..2.01).contains(&v), "interval {v} out of [1, 2)");
        }
        // First should be 1.0 (unison)
        assert!(
            (intervals[0] - 1.0).abs() < 0.01,
            "first interval should be ~1.0"
        );
    }

    #[test]
    fn test_interval_frequencies() {
        let intervals = vec![1.0, 9.0 / 8.0, 5.0 / 4.0, 4.0 / 3.0, 3.0 / 2.0];
        let freqs = interval_frequencies(10, 100.0, &intervals, 5);
        assert_eq!(freqs.len(), 10);
        assert_abs_diff_eq!(freqs[0], 100.0, epsilon = 1e-5);
        assert_abs_diff_eq!(freqs[4], 150.0, epsilon = 1e-5); // 100 * 3/2
        assert_abs_diff_eq!(freqs[5], 200.0, epsilon = 1e-5); // 100 * 2 * 1
    }
}
