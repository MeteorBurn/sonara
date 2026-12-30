//! Does every toolbox function without a Python binding work on real tracks?
//!
//! "works" counts the tracks on which the call ended without an error or a panic and returned
//! ordinary numbers. Beside it stands what it returned: the number itself, or the mean size of the
//! numbers in an array, as the median over the tracks. The values are only shown: nothing judges
//! them and nothing compares them with the gate. The functions of the Python package are in
//! `tests/python/test_toolbox.py`; the parts of the track analysis belong to the gate.
//!
//! The tracks are those of `scripts/tracks.json` (not in git). Run it by hand:
//!
//! ```text
//! cargo test --release -p sonara --test toolbox -- --ignored --nocapture
//! ```

use ndarray::{s, Array, Array1, Array2, Dimension};
use sonara::types::{ComplexFloat, PadMode, WindowSpec};
use sonara::{beat, beatgrid, decompose, effects, filters, onset, segment, sequence};
use sonara::core::{audio, fft, spectrum};
use sonara::dsp::{extrema, iir, windows};
use sonara::feature::{inverse, rhythm, spectral};
use sonara::util::{matching, utils};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Function, and its number or the reason it does not work.
type Line = (&'static str, Result<f64, String>);

/// All numbers of a result; an error becomes its text.
trait Nums {
    fn nums(&self) -> Result<Vec<f64>, String>;
}
impl Nums for f32 { fn nums(&self) -> Result<Vec<f64>, String> { Ok(vec![f64::from(*self)]) } }
impl Nums for usize { fn nums(&self) -> Result<Vec<f64>, String> { Ok(vec![*self as f64]) } }
impl Nums for bool { fn nums(&self) -> Result<Vec<f64>, String> { Ok(vec![f64::from(u8::from(*self))]) } }
impl Nums for ComplexFloat { fn nums(&self) -> Result<Vec<f64>, String> { Ok(vec![f64::from(self.norm())]) } }
impl<T: Nums> Nums for Vec<T> { fn nums(&self) -> Result<Vec<f64>, String> { self.iter().map(Nums::nums).collect::<Result<Vec<_>, _>>().map(|v| v.concat()) } }
impl<T: Nums, D: Dimension> Nums for Array<T, D> { fn nums(&self) -> Result<Vec<f64>, String> { self.iter().map(Nums::nums).collect::<Result<Vec<_>, _>>().map(|v| v.concat()) } }
impl<A: Nums, B: Nums> Nums for (A, B) { fn nums(&self) -> Result<Vec<f64>, String> { Ok([self.0.nums()?, self.1.nums()?].concat()) } }
impl<T: Nums> Nums for sonara::Result<T> { fn nums(&self) -> Result<Vec<f64>, String> { self.as_ref().map_err(ToString::to_string)?.nums() } }

fn call(work: impl FnOnce() -> Result<Vec<f64>, String>) -> Result<f64, String> {
    let v = catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|e| {
        let text = e.downcast_ref::<String>().cloned();
        Err(format!("panic: {}", text.or_else(|| e.downcast_ref::<&str>().map(ToString::to_string)).unwrap_or_default()))
    })?;
    let odd = v.iter().filter(|x| !x.is_finite()).count();
    match (v.len(), odd) {
        (0, _) => Err("empty".into()),
        (n, 0) => Ok(v.iter().map(|x| x.abs()).sum::<f64>() / n as f64),
        (n, _) => Err(format!("{odd} of {n} are not numbers")),
    }
}
macro_rules! run { ($($name:literal => $call:expr),* $(,)?) => { vec![$(($name, call(|| ($call).nums()))),*] } }

fn functions(path: &std::path::Path) -> Vec<Line> {
    let hann = WindowSpec::Named("hann".into());
    let whole = audio::load(path, 22050, true, 0.0, 0.0).expect("a readable track").0;
    let clip: Array1<f32> = whole.slice(s![60 * 22050..70 * 22050]).to_owned();
    let (y, w) = (clip.view(), whole.view());
    let d = spectrum::stft(y, 2048, None, None, &hann, true, PadMode::Constant).unwrap();
    let mag = d.mapv(|c| c.norm());
    let pow = mag.mapv(|v| v * v);
    let env = onset::onset_strength(y, 22050, 512).unwrap();
    let wenv = onset::onset_strength(w, 22050, 512).unwrap();
    let mel = spectral::melspectrogram(None, Some(pow.view()), 22050.0, 2048, 512, 128, 0.0, 0.0, 2.0).unwrap();
    let mfcc = spectral::mfcc(Some(y), None, 22050.0, 20, 2048, 512, 128, 0.0, 0.0).unwrap();
    let chroma = spectral::chroma_stft(None, Some(pow.view()), 22050.0, 2048, 512, 12, 0.0).unwrap();
    let (bpm, beats) = beat::beat_track(Some(w), None, 22050, 512, 120.0, 100.0, true).unwrap();
    let onsets = extrema::argrelmax(env.view(), 5);
    let rec = segment::recurrence_matrix(
        chroma.view(),
        Some(5),
        1,
        segment::DistanceMetric::Euclidean,
        true,
        segment::RecurrenceMode::Connectivity,
        segment::BandwidthMode::MedKScalar,
        false,
    )
    .unwrap();
    let cost = segment::cross_similarity(
        chroma.view(),
        chroma.slice(s![.., ..200]),
        Some(5),
        segment::DistanceMetric::Euclidean,
        segment::RecurrenceMode::Affinity,
        segment::BandwidthMode::MedKScalar,
    )
    .unwrap();
    // Two states, quiet and loud: a frame of the mean level is as likely one as the other.
    let level = mag.map_axis(ndarray::Axis(0), |f| f.sum());
    let mean = level.mean().unwrap();
    let logp = Array2::from_shape_fn((2, level.len()), |(k, t)| { let p = (0.5 * level[t] / mean).clamp(0.01, 0.99); if k == 1 { p.ln() } else { (1.0 - p).ln() } });
    let logt = sequence::transition_loop(2, 0.9).mapv(f32::ln);
    let (b, a) = (ndarray::arr1(&[1.0f32, -0.97]), ndarray::arr1(&[1.0f32]));
    let times = |v: &[usize]| v.iter().map(|&f| f as f32 * 512.0 / 22050.0).collect::<Vec<f32>>();
    let spans = |v: &[usize]| Array2::from_shape_fn((v.len() - 1, 2), |(i, k)| v[i + k] as f32);
    let half: Vec<usize> = onsets.iter().step_by(2).copied().collect();
    let gate = utils::fix_frames(&onsets, 0, env.len());

    run! {
        "effects::hpss" => effects::hpss(y, 31, 1.0),
        "effects::harmonic" => effects::harmonic(y, 31, 1.0),
        "effects::percussive" => effects::percussive(y, 31, 1.0),
        "effects::time_stretch" => effects::time_stretch(y, 1.3),
        "effects::pitch_shift" => effects::pitch_shift(y, 22050, 2.0, 12),
        "effects::remix" => effects::remix(y, &[(44100, 88200), (0, 44100)]),
        "effects::preemphasis" => effects::preemphasis(y, 0.97),
        "effects::deemphasis" => effects::deemphasis(y, 0.97),
        "decompose::hpss" => decompose::hpss(mag.view(), 31, 1.0, 2.0),
        "decompose::decompose_nmf" => decompose::decompose_nmf(mel.view(), 4, 50),
        "decompose::nn_filter" => decompose::nn_filter(chroma.view(), None, decompose::NnAggregate::Median, Some(5), 1, segment::DistanceMetric::Cosine),
        "beat::beat_track" => beat::beat_track(Some(w), None, 22050, 512, 120.0, 100.0, true).map(|r| r.0),
        "beat::beat_track_detailed" => beat::beat_track_detailed(Some(w), None, 22050, 512, 120.0, 100.0, true, Some(70.0), Some(180.0)).map(|r| r.0.tempo),
        "beat::plp" => beat::plp(y, 22050, 512, 30.0, 300.0),
        "beatgrid::grid_offset" => beatgrid::grid_offset(&beats, 22050, 512),
        "beatgrid::grid_stability" => beatgrid::grid_stability(&beats),
        "beatgrid::detect_downbeats" => beatgrid::detect_downbeats(&beats, wenv.view(), 4).len(),
        "beatgrid::beat_numbers" => beatgrid::beat_numbers(&beats, 60.0 * 22050.0 / 512.0 / f64::from(bpm)).len(),
        "beatgrid::analyze_grid" => beatgrid::analyze_grid(&beats, wenv.view(), 22050, 512, 4).downbeats.len(),
        "audio::load_with_tags" => audio::load_with_tags(path, 22050, true, 60.0, 10.0, true).map(|r| r.0),
        "audio::stream" => audio::stream(path, 64, 2048, 512, 22050, true),
        "fft::rfft_alloc" => fft::rfft_alloc(&mut clip.to_vec()[..2048]),
        "fft::rfft" => { let mut o = vec![ComplexFloat::default(); 1025]; fft::rfft(&mut clip.to_vec()[..2048], &mut o).map(|()| o) },
        "fft::irfft_alloc" => fft::irfft_alloc(&mut d.column(200).to_vec(), 2048),
        "fft::irfft" => { let mut o = vec![0f32; 2048]; fft::irfft(&mut d.column(200).to_vec(), &mut o).map(|()| o) },
        "fft::max_columns_in_block" => fft::max_columns_in_block(2048),
        "spectrum::stft_power" => spectrum::stft_power(y, 2048, 512, &hann, true, PadMode::Constant, 2.0),
        "spectrum::spectrogram" => spectrum::spectrogram(Some(y), None, 2048, 512, 1.0, &hann, true, PadMode::Constant).map(|r| r.0),
        "spectrum::iirt" => spectrum::iirt(y, 22050, 2048, 512, true, 0.0, None, 85),
        "spectrum::reassigned_spectrogram" => spectrum::reassigned_spectrogram(y, 22050, 2048, 512),
        "spectrum::fmt" => spectrum::fmt(env.view(), 0.5, None),
        "extrema::argrelmax" => extrema::argrelmax(env.view(), 5).len(),
        "extrema::argrelmin" => extrema::argrelmin(env.view(), 5).len(),
        "iir::lfilter" => iir::lfilter(b.view(), a.view(), y),
        "iir::filtfilt" => iir::filtfilt(b.view(), a.view(), y),
        "iir::sosfiltfilt" => iir::sosfiltfilt(&[&[1.0, -0.97, 0.0, 1.0, 0.0, 0.0]], y),
        "windows::hann" => windows::hann(2048, true),
        "windows::hamming" => windows::hamming(2048, true),
        "windows::blackman" => windows::blackman(2048, true),
        "windows::bartlett" => windows::bartlett(2048, true),
        "windows::boxcar" => windows::boxcar(2048),
        "windows::kaiser" => windows::kaiser(2048, 14.0, true),
        "windows::tukey" => windows::tukey(2048, 0.5, true),
        "windows::gaussian" => windows::gaussian(2048, 300.0, true),
        "windows::get_window" => windows::get_window(&hann, 2048, true),
        "inverse::mel_to_stft" => inverse::mel_to_stft(mel.view(), 22050.0, 2048, 2.0),
        "inverse::mel_to_audio" => inverse::mel_to_audio(mel.view(), 22050.0, 2048, 512, 8),
        "inverse::mfcc_to_mel" => inverse::mfcc_to_mel(mfcc.view(), 128),
        "inverse::mfcc_to_audio" => inverse::mfcc_to_audio(mfcc.view(), 22050.0, 2048, 512, 128, 8),
        "rhythm::tempogram" => rhythm::tempogram(None, Some(env.view()), 22050, 512, 384),
        "rhythm::fourier_tempogram" => rhythm::fourier_tempogram(None, Some(env.view()), 22050, 512, 384),
        "rhythm::tempogram_ratio" => rhythm::tempogram_ratio(rhythm::tempogram(None, Some(env.view()), 22050, 512, 384).unwrap().view(), 22050, 512),
        "spectral::tonnetz" => spectral::tonnetz(Some(y), None, 22050, 512),
        "spectral::spectral_bandwidth" => spectral::spectral_bandwidth(Some(y), None, 22050.0, 2048, 512, 2.0),
        "spectral::spectral_rolloff" => spectral::spectral_rolloff(Some(y), None, 22050.0, 2048, 512, 0.85),
        "spectral::spectral_flatness" => spectral::spectral_flatness(Some(y), None, 2048, 512, 1e-10, 2.0),
        "spectral::spectral_contrast" => spectral::spectral_contrast(Some(y), None, 22050.0, 2048, 512, 6, 200.0, 0.02),
        "spectral::zero_crossing_rate" => spectral::zero_crossing_rate(y, 2048, 512),
        "spectral::poly_features" => spectral::poly_features(mag.view(), 22050.0, 2048, 1),
        "filters::chroma" => filters::chroma(22050.0, 2048, 12, 0.0),
        "filters::constant_q_lengths" => filters::constant_q_lengths(22050.0, 32.703, 84, 12, 1.0, "hann"),
        "filters::get_window" => filters::get_window(&hann, 2048, true),
        "filters::window_bandwidth" => filters::window_bandwidth("hann", 1000),
        "filters::window_sumsquare" => filters::window_sumsquare(&hann, 100, 512, 2048, 2048),
        "filters::cq_to_chroma" => filters::cq_to_chroma(84, 12, 12, None),
        "filters::diagonal_filter" => filters::diagonal_filter(&hann, 9, 1.0, None, false),
        "filters::semitone_filterbank" => filters::semitone_filterbank(None, 85, 0.0).map(|(fb, _)| fb.len()),
        "onset::onset_strength_multi" => onset::onset_strength_multi(y, 22050, 512, 1, None),
        "onset::onset_backtrack" => onset::onset_backtrack(&onsets, env.view()),
        "segment::recurrence_matrix" => segment::recurrence_matrix(chroma.view(), Some(5), 1, segment::DistanceMetric::Euclidean, true, segment::RecurrenceMode::Connectivity, segment::BandwidthMode::MedKScalar, false),
        "segment::cross_similarity" => segment::cross_similarity(chroma.view(), chroma.slice(s![.., ..200]), Some(5), segment::DistanceMetric::Euclidean, segment::RecurrenceMode::Affinity, segment::BandwidthMode::MedKScalar),
        "segment::recurrence_to_lag" => segment::recurrence_to_lag(rec.view(), true, 1),
        "segment::lag_to_recurrence" => segment::lag_to_recurrence(segment::recurrence_to_lag(rec.view(), true, 1).unwrap().view(), 1),
        "segment::path_enhance" => segment::path_enhance(rec.view(), 9, &hann, 2.0, None, 7, false, true),
        "segment::subsegment" => segment::subsegment(chroma.view(), &gate, 4).map(|v| v.len()),
        "sequence::dtw" => sequence::dtw(cost.view(), None).map(|r| r.0),
        "sequence::dtw_backtracking" => sequence::dtw_backtracking(sequence::dtw(cost.view(), None).unwrap().0.view(), &[(1, 1), (0, 1), (1, 0)]).map(|p| p.len()),
        "sequence::rqa" => sequence::rqa(rec.view(), 1.0, 1.0, true, true).map(|r| r.0),
        "sequence::viterbi" => sequence::viterbi(logp.view(), logt.view(), None),
        "sequence::viterbi_discriminative" => sequence::viterbi_discriminative(logp.view(), logt.view(), None),
        "sequence::viterbi_binary" => sequence::viterbi_binary(logp.view(), logt.view()),
        "sequence::transition_uniform" => sequence::transition_uniform(4),
        "sequence::transition_loop" => sequence::transition_loop(4, 0.9),
        "sequence::transition_cycle" => sequence::transition_cycle(4, 0.9),
        "sequence::transition_local" => sequence::transition_local(4, 3),
        "matching::match_intervals" => matching::match_intervals(spans(&half).view(), spans(&onsets).view()),
        "matching::match_events" => matching::match_events(&times(&half), &times(&onsets)),
        "utils::frame" => utils::frame(y, 2048, 512),
        "utils::valid_audio" => utils::valid_audio(y),
        "utils::is_positive_int" => utils::is_positive_int(3.0),
        "utils::valid_intervals" => utils::valid_intervals(&spans(&onsets)),
        "utils::pad_center" => utils::pad_center(y, clip.len() + 1000),
        "utils::expand_to" => utils::expand_to(y, 3, -2),
        "utils::fix_length" => utils::fix_length(y, clip.len() + 1000),
        "utils::fix_frames" => utils::fix_frames(&onsets, 0, env.len()),
        "utils::normalize" => utils::normalize(y, "l2", None),
        "utils::localmax" => utils::localmax(env.view()),
        "utils::localmin" => utils::localmin(env.view()),
        "utils::peak_pick" => utils::peak_pick(env.view(), 3, 3, 3, 5, 0.5, 10).len(),
        "utils::softmask" => utils::softmask(env.view(), Array1::from_elem(env.len(), 1.0).view(), 2.0),
        "utils::sync" => utils::sync(&chroma, &gate[1..], "mean"),
        "utils::tiny" => utils::tiny(1.0f32),
        "utils::abs2_complex" => utils::abs2_complex(d[[40, 200]]),
        "utils::abs2" => utils::abs2(y),
        "utils::phasor" => utils::phasor(y),
    }
}

#[test]
#[ignore = "run by hand: needs the real tracks of scripts/tracks.json"]
fn every_function_works_on_real_tracks() {
    let list = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/tracks.json");
    let list = std::fs::read_to_string(list).expect("scripts/tracks.json, which is not in git");
    // A track is a key two spaces deep; its values are deeper.
    let tracks: Vec<&str> = list.lines().filter_map(|l| l.strip_prefix("  \"")?.strip_suffix("\": {")).collect();
    assert!(!tracks.is_empty(), "no tracks in scripts/tracks.json");

    let results: Vec<Vec<Line>> = tracks.par_iter().map(|t| functions(t.as_ref())).collect();

    let mut table: BTreeMap<&str, (Vec<f64>, Vec<String>)> = BTreeMap::new();
    for (name, result) in results.into_iter().flatten() {
        let (values, errors) = table.entry(name).or_default();
        match result {
            Ok(v) => values.push(v),
            Err(e) => errors.push(e),
        }
    }
    println!("{} toolbox functions, {} tracks\n\n{:36}{:10}Sonara", table.len(), tracks.len(), "function", "works");
    for (name, (values, errors)) in &mut table {
        values.sort_by(f64::total_cmp);
        let middle = values.get(values.len() / 2).map_or(String::new(), |v| format!("{v:.6}"));
        let works = format!("{} of {}", values.len(), tracks.len());
        println!("{name:36}{works:10}{middle} {}", errors.first().map_or("", String::as_str));
    }
    let broken: Vec<&str> = table.iter().filter(|(_, (_, errors))| !errors.is_empty()).map(|(name, _)| *name).collect();
    assert!(broken.is_empty(), "do not work on every track: {broken:?}");
}
