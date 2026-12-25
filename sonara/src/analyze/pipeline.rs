//! The analysis of one mono signal, `analyze_signal_inner`: it takes the cached tables, runs
//! the frame pass, computes the track-level values by calling the feature files and assembles
//! `TrackAnalysis`. The constants shared with the frame pass and the feature files
//! (`N_FFT`, `N_MELS`, `N_BINS`, `HOP_LENGTH`, `FRAME_CHUNK`, `PARALLEL_THRESHOLD`,
//! `MEL_TOP_DB`) are defined here.

#[cfg(feature = "bench-internals")]
use std::cell::RefCell;

use ndarray::{s, Array1, Array2};

use super::config::AnalysisConfig;
use super::frame_pass::{frame_pass, FramePass};
use super::input::ChannelMeasures;
use super::tables::analysis_tables;
use super::track_analysis::{AnalysisProvenance, TrackAnalysis, ANALYSIS_SCHEMA_VERSION};
use crate::core::spectrum;
use crate::error::{Result, SonaraError};
use crate::feature::aggression::{aggression_from_frames, AggressionRhythm};
use crate::feature::chroma::chroma_series_mean;
use crate::feature::contrast::{contrast_mean, contrast_std};
use crate::feature::frame_stats::{
    dynamic_range_db, series_delta_mean, series_std, sorted_iqr, sorted_quantile, sorted_series,
    sounding_frames,
};
use crate::feature::mel_bands::mel_bands;
use crate::feature::mfcc::mfcc_series_mean;
use crate::feature::rhythm_levels::rhythm_levels;
use crate::feature::silence::silence_offsets;
use crate::feature::spectral_shape::spectral_shape_means;
use crate::feature::spectral_texture::spectral_texture_summary;
use crate::feature::tuning::tuning_summary;
use crate::feature::zero_crossing::frame_zero_crossing_rates;
use crate::perceptual;
use crate::types::*;
use crate::vocal::{instrumentalness_from_vocalness, vocalness_heuristic_v2};

/// Minimum number of frames to justify rayon thread overhead.
pub(crate) const PARALLEL_THRESHOLD: usize = 32;

/// Frames computed (in parallel) and scattered per batch in the fused pass;
/// bounds the per-frame results, incl. `spectral_texture`'s normalized
/// spectra, held at once.
pub(crate) const FRAME_CHUNK: usize = 512;

/// FFT size (samples) of one analysis frame.
pub(crate) const N_FFT: usize = 2048;

/// Number of mel bands in the mel spectrogram.
pub(crate) const N_MELS: usize = 128;

/// Number of frequency bins in one frame's spectrum.
pub(crate) const N_BINS: usize = N_FFT / 2 + 1;

/// STFT hop length (samples) used by the main analysis pass. All frame-index
/// fields on [`TrackAnalysis`] (`beats`, `onset_frames`, `downbeats`) convert
/// to time as `frame * HOP_LENGTH / sample_rate`.
pub(crate) const HOP_LENGTH: usize = 512;

/// Dynamic range kept in the log-mel matrix below its loudest cell, in dB.
pub(crate) const MEL_TOP_DB: Float = 80.0;

#[cfg(feature = "bench-internals")]
thread_local! {
    // Armed by `analyze_file_with_rhythm_envelopes`: the fused pass on this
    // thread leaves its rhythm envelopes here for the bench runner.
    pub(crate) static RHYTHM_CAPTURE: RefCell<Option<Option<crate::onset::RhythmEnvelopes>>> =
        const { RefCell::new(None) };
}

#[cfg(feature = "bench-internals")]
fn capture_rhythm_envelopes(envelopes: &crate::onset::RhythmEnvelopes) {
    RHYTHM_CAPTURE.with(|slot| {
        if let Some(captured) = slot.borrow_mut().as_mut() {
            *captured = Some(envelopes.clone());
        }
    });
}

// ============================================================
// Core implementation
// ============================================================

pub(crate) fn analyze_signal_inner(
    y: ndarray::ArrayView1<Float>,
    sr: u32,
    extended: bool,
    zero_crossing_rate: Float,
    config: &AnalysisConfig,
    frame_chunk: usize,
    measured: ChannelMeasures,
) -> Result<TrackAnalysis> {
    let wants_aggression = config.needs_aggression();

    let sr_f = sr as Float;
    let n_fft = N_FFT;
    let hop_length = HOP_LENGTH;
    let n_mels = N_MELS;

    let duration_sec = y.len() as Float / sr_f;

    // ================================================================
    // SETUP: mel filterbank, window, padding (cached across calls)
    // ================================================================

    let tables = analysis_tables(sr, sr_f, n_fft, n_mels, N_BINS);

    let pad = n_fft / 2;
    let mut y_padded = Array1::<Float>::zeros(y.len() + 2 * pad);
    y_padded.slice_mut(s![pad..pad + y.len()]).assign(&y);
    let n = y_padded.len();
    if n < n_fft {
        return Err(SonaraError::InsufficientData {
            needed: n_fft,
            got: n,
        });
    }
    let y_raw = y_padded.as_slice().unwrap();

    // ================================================================
    // SINGLE PASS: FFT → mel + centroid + rms + (extended features)
    // Also computes chroma via proper filterbank and stores power spectrum
    // All extended features are fused into this single FFT pass.
    // ================================================================

    let FramePass {
        n_frames,
        mel_spec,
        centroids,
        rms_frames,
        bandwidths,
        rolloffs,
        flatnesses,
        chroma_raw,
        contrast_frames,
        mut hpcp_raw,
        aggression_crest_db,
        wants_spectral_shape,
        wants_spectral_texture,
        wants_tuning,
        shape_sum,
        shape_count,
        texture_sum,
        texture_count,
        flux_sq_sum,
        tuning_sum,
        tuning_frames,
        dissonance_acc,
        hpss_percussive_ratio,
    } = frame_pass(y_raw, sr, &tables, config, extended, frame_chunk);

    // ================================================================
    // ONSET STRENGTH from mel spectrogram (no additional FFT)
    // ================================================================

    let s_db = spectrum::power_to_db(mel_spec.view(), 1.0, 1e-10, Some(MEL_TOP_DB));
    // The beat envelope and the bar phase (`detect_downbeats_phrase`) read log1p
    // of the mel power; everything else below reads the dB copy.
    let log1p_mel = mel_spec.mapv(Float::ln_1p);
    drop(mel_spec);

    let (mel_bands_mean, mel_bands_std, mel_bands_floor_db) = if config.wants("mel_bands") {
        mel_bands(&s_db, n_frames)
    } else {
        (None, None, None)
    };

    // Tempo and its candidates follow the broadband envelope, the beat tracker
    // the log1p mel bins below 3.2 kHz, and the downbeat fallback weighs the kick (below 200 Hz)
    // against the snare body (200-800 Hz): one loop feeds all four.
    let rhythm = crate::onset::rhythm_envelopes_from_log_mel(
        s_db.view(),
        log1p_mel.view(),
        sr,
        n_fft,
        hop_length,
    );
    // `structure` cuts on the bars of the grid, so it needs them too.
    let wants_grid = config.wants("beatgrid");
    let wants_bars = wants_grid || config.wants("structure");
    let phrase_mel = wants_bars.then_some(log1p_mel);
    #[cfg(feature = "bench-internals")]
    capture_rhythm_envelopes(&rhythm);
    let crate::onset::RhythmEnvelopes {
        onset: oenv_padded,
        beat: beat_env_padded,
        low: low_env_padded,
        mid: mid_env_padded,
    } = rhythm;

    // ================================================================
    // BEAT TRACKING + ONSET DETECTION
    // ================================================================

    // The aggression components must not see the caller's range fold (the canonical
    // lane tracks without one), so with a range they also get the range-free beats.
    let want_range_free_beats = wants_aggression && config.bpm_min.is_some();
    // `beat_positions`: the beats at sub-frame precision, for the tempo curve and
    // the grid stability (whole frames quantize both).
    let (tempo_estimate, mut beats, range_free_beats, mut beat_positions) =
        crate::beat::beat_track_with_range_free_beats(
            None,
            Some(oenv_padded.view()),
            sr,
            hop_length,
            120.0,
            100.0,
            true,
            config.bpm_min,
            config.bpm_max,
            Some(beat_env_padded.view()),
            want_range_free_beats,
        )?;
    let tracked_bpm_raw = tempo_estimate.tempo_raw;
    let (mut bpm, mut bpm_raw) = (tempo_estimate.tempo, tracked_bpm_raw);
    let bpm_candidates = tempo_estimate.candidates;

    // The beats of an ending are carried on by the grid, not heard: the meter, the
    // bar phase, the tempo confidence and the aggression read the first `n_tracked`.
    let mut n_tracked = beats.len();
    let (leading_silence, trailing_silence) =
        silence_offsets(rms_frames.as_slice().unwrap(), sr, hop_length, -60.0);
    let silent_frames = (trailing_silence * sr_f / hop_length as Float).round() as usize;
    beat_positions.carry_grid_to(n_frames - silent_frames, &mut beats);

    // Another algorithm's grid takes the place of the tracked beats and their tempo. The
    // aggression components keep the tracked ones: their own lane knows no other. So does
    // `grid_stability`, which asks how evenly the music keeps time. Where that algorithm
    // finds no beats there are none; only the tempo is then the tracker's.
    let mut range_free_beats = range_free_beats;
    let mut bar_numbers = None;
    if let Some(grid) = measured.grid {
        let heard_until = n_tracked.checked_sub(1).map(|last| beats[last]);
        if wants_aggression && range_free_beats.is_none() {
            range_free_beats = Some(beats[..n_tracked].to_vec());
        }
        if !grid.beats.is_empty() {
            (bpm, bpm_raw) = (grid.bpm, grid.bpm_raw);
        }
        let frame_rate = f64::from(sr) / hop_length as f64;
        let on_grid = grid.beats.iter().map(|b| (b.time * frame_rate, b.number));
        let (reported, numbers): (Vec<f64>, Vec<u8>) =
            on_grid.filter(|(t, _)| (t.round() as usize) < n_frames).unzip();
        beats = reported.iter().map(|t| t.round() as usize).collect();
        n_tracked = heard_until.map_or(0, |end| beats.partition_point(|&b| b <= end));
        if n_tracked == 0 {
            n_tracked = beats.len();
        }
        beat_positions.reported = reported;
        beat_positions.grid_period = Some(60.0 * frame_rate / f64::from(bpm));
        bar_numbers = Some(numbers);
    }

    let onset_frames = crate::onset::onset_detect(
        None,
        Some(oenv_padded.view()),
        sr,
        hop_length,
        false,
        0.07,
        0,
    )?;

    // ================================================================
    // Zero crossings (trivial, time-domain)
    // ================================================================

    let zcr = zero_crossing_rate;

    // ================================================================
    // Loudness (ITU-R BS.1770 / EBU R128), measured on the channels
    // ================================================================

    let ebu = measured.loudness;
    // The absolute gate where the standard gives no value: digital silence or
    // a signal shorter than one 400 ms block.
    let loudness_lufs = ebu
        .integrated_lufs
        .unwrap_or(crate::native_dynamics::ABS_GATE_LUFS as Float);

    // --- loudness ---
    // The rest of the measurement is opt-in (Full mode or `features=["loudness"]`).
    let wants_loudness = config.wants("loudness");
    let loudness_curve = wants_loudness.then_some(ebu.short_term_curve);
    let ebu_opt = |value: Option<Float>| value.filter(|_| wants_loudness);
    // --- end loudness ---

    // `native_dynamics` and `amplitude_envelope` share one pass over the channels.
    let (sample_peak_dbfs, crest_factor_db, crest_factor_frame_mean_db) = match &measured.dynamics {
        Some(d) if config.wants("native_dynamics") => (
            d.sample_peak_dbfs,
            d.crest_factor_db,
            d.crest_factor_frame_mean_db,
        ),
        _ => (None, None, None),
    };
    let wants_envelope = config.wants("amplitude_envelope");
    let amplitude_envelope = measured
        .dynamics
        .filter(|_| wants_envelope)
        .map(|d| d.envelope);
    let stereo = measured.stereo.unwrap_or_default();

    // ================================================================
    // EXTENDED: MFCCs via pre-computed DCT matrix (no per-frame cos())
    // ================================================================

    let (mfcc_frames, mfcc_mean) = if extended {
        let (series, mean) = mfcc_series_mean(n_frames, n_mels, &tables.dct_matrix, &s_db);
        (series, Some(mean))
    } else {
        (Vec::new(), None)
    };

    // ================================================================
    // CHROMA: proper filterbank (always, computed in the fused loop)
    // L-inf normalize per frame, then average across frames.
    // ================================================================

    let (chroma_frames, chroma_mean) = if extended && n_frames > 0 {
        let (series, mean) = chroma_series_mean(n_frames, &chroma_raw);
        (series, Some(mean))
    } else {
        (Vec::new(), None)
    };

    let sounding: Vec<usize> = if extended {
        sounding_frames(&rms_frames, n_frames)
    } else {
        Vec::new()
    };

    // ================================================================
    // SPECTRAL CONTRAST: aggregated from fused frame loop
    // ================================================================

    let spectral_contrast_mean = if extended && n_frames > 0 {
        Some(contrast_mean(&contrast_frames, &sounding))
    } else {
        None
    };

    // ================================================================
    // Aggregate results
    // ================================================================

    let rms_mean = rms_frames.iter().sum::<Float>() / rms_frames.len() as Float;
    let rms_max = rms_frames.iter().copied().fold(0.0_f32, Float::max);

    let dynamic_range_db = dynamic_range_db(&rms_frames);

    let centroid_mean = centroids.iter().sum::<Float>() / centroids.len().max(1) as Float;
    let onset_density = onset_frames.len() as Float / duration_sec;

    let bpm_confidence =
        crate::beat::bpm_confidence(&bpm_candidates, &beats[..n_tracked], bpm, duration_sec, onset_density);

    let spectral_bandwidth_mean = if extended {
        Some(bandwidths.iter().sum::<Float>() / bandwidths.len().max(1) as Float)
    } else {
        None
    };

    let spectral_rolloff_mean = if extended {
        Some(rolloffs.iter().sum::<Float>() / rolloffs.len().max(1) as Float)
    } else {
        None
    };

    let flatness_sounding: Vec<Float> = sounding.iter().map(|&t| flatnesses[t]).collect();
    let spectral_flatness_mean = if extended {
        Some(if flatness_sounding.is_empty() {
            0.0
        } else {
            flatness_sounding.iter().sum::<Float>() / flatness_sounding.len() as Float
        })
    } else {
        None
    };

    let shape_means = spectral_shape_means(wants_spectral_shape, shape_sum, shape_count);

    let (texture_means, spectral_flux_std) =
        spectral_texture_summary(wants_spectral_texture, texture_sum, texture_count, flux_sq_sum);

    let (tuning_confidence, tuning_offset_cents) =
        tuning_summary(wants_tuning, tuning_sum, tuning_frames);

    // ================================================================
    // FRAME STATISTICS (MIR_FEATURES group 1.2): std / delta / quantiles
    // over the same frames as the `_mean` fields. Which statistic each
    // feature gets follows the spec, not a uniform set.
    // ================================================================

    let rms_slice = rms_frames.as_slice().unwrap();
    let rms_sorted = sorted_series(rms_slice);
    let rms_std = Some(series_std(rms_slice));
    let rms_delta_mean = Some(series_delta_mean(rms_slice));
    let rms_iqr = Some(sorted_iqr(&rms_sorted));
    let rms_p10 = Some(sorted_quantile(&rms_sorted, 0.10));
    let rms_p90 = Some(sorted_quantile(&rms_sorted, 0.90));

    let centroid_slice = centroids.as_slice().unwrap();
    let spectral_centroid_std = Some(series_std(centroid_slice));
    let spectral_centroid_delta_mean = Some(series_delta_mean(centroid_slice));
    let spectral_centroid_iqr = Some(sorted_iqr(&sorted_series(centroid_slice)));

    let zero_crossing_rate_std = Some(series_std(&frame_zero_crossing_rates(
        y_raw, n_fft, hop_length, n_frames,
    )));

    let bandwidth_slice = bandwidths.as_slice().unwrap();
    let spectral_bandwidth_std = extended.then(|| series_std(bandwidth_slice));
    let spectral_bandwidth_delta_mean = extended.then(|| series_delta_mean(bandwidth_slice));

    let rolloff_slice = rolloffs.as_slice().unwrap();
    let rolloff_sorted = sorted_series(rolloff_slice);
    let spectral_rolloff_std = extended.then(|| series_std(rolloff_slice));
    let spectral_rolloff_p10 = extended.then(|| sorted_quantile(&rolloff_sorted, 0.10));
    let spectral_rolloff_p90 = extended.then(|| sorted_quantile(&rolloff_sorted, 0.90));

    let flatness_slice = flatness_sounding.as_slice();
    let flatness_sorted = sorted_series(flatness_slice);
    let spectral_flatness_std = extended.then(|| series_std(flatness_slice));
    let spectral_flatness_iqr = extended.then(|| sorted_iqr(&flatness_sorted));
    let spectral_flatness_p10 = extended.then(|| sorted_quantile(&flatness_sorted, 0.10));
    let spectral_flatness_p90 = extended.then(|| sorted_quantile(&flatness_sorted, 0.90));

    // Vector features follow their `_mean` (`None` exactly when it is).
    let spectral_contrast_std = spectral_contrast_mean
        .as_ref()
        .map(|_| contrast_std(&contrast_frames, &sounding));
    let mfcc_std = mfcc_mean.as_ref().map(|_| {
        mfcc_frames
            .iter()
            .map(|s| series_std(s))
            .collect::<Vec<Float>>()
    });
    let mfcc_delta_mean = mfcc_mean.as_ref().map(|_| {
        mfcc_frames
            .iter()
            .map(|s| series_delta_mean(s))
            .collect::<Vec<Float>>()
    });
    let chroma_std = chroma_mean.as_ref().map(|_| {
        chroma_frames
            .iter()
            .map(|s| series_std(s))
            .collect::<Vec<Float>>()
    });
    let chroma_delta_mean = chroma_mean.as_ref().map(|_| {
        chroma_frames
            .iter()
            .map(|s| series_delta_mean(s))
            .collect::<Vec<Float>>()
    });

    // ================================================================
    // RHYTHM: Tempo curve & time signature
    // ================================================================

    let (tempo_curve, tempo_variability) = if extended && config.wants("tempo_curve") {
        let tc = crate::beat::tempo_curve_at(&beat_positions.reported, sr, hop_length, Some(5));
        let tv = crate::beat::tempo_variability(&tc);
        (Some(tc), Some(tv))
    } else {
        (None, None)
    };

    // The grid takes its bar length from the meter, requested or not, so that
    // `downbeats` and `segments` do not depend on what else was asked for.
    let meter = if extended && (config.wants("time_signature") || wants_bars) {
        // Frame rounding can make the same drum sound recur every third beat.
        let beat_times: Vec<f64> = beats[..n_tracked]
            .iter()
            .enumerate()
            .map(|(i, &frame)| {
                let time = if beat_positions.grid_period.is_some() {
                    beat_positions.reported[i]
                } else {
                    frame as f64
                };
                time * hop_length as f64 / sr as f64
            })
            .collect();
        crate::feature::rhythm::meter_from_beats(y, sr, &beat_times)
    } else {
        None
    };
    let (time_signature, time_signature_confidence) = if extended && config.wants("time_signature")
    {
        let undecided = || Some(String::from("N/A"));
        match meter {
            Some((Some(n), confidence)) => (Some(format!("{n}/4")), Some(confidence)),
            Some((None, confidence)) => (undecided(), Some(confidence)),
            None => (undecided(), None),
        }
    } else {
        (None, None)
    };

    // ================================================================
    // BEAT GRID: offset, downbeats, stability (opt-in via features)
    // Reuses the beats, the log1p mel power and the chroma of the pass.
    // Runs in Full mode or when requested via features=["beatgrid"]; the bar
    // starts are also found for `structure`, without entering the result.
    // ================================================================

    // Three beats a bar where the meter is found to be triple, else four.
    let beats_per_bar = match meter {
        Some((Some(n), _)) => n,
        _ => crate::beatgrid::DEFAULT_BEATS_PER_BAR,
    };

    // A grid with its own count of four keeps it, unless the meter is triple.
    let bar_numbers = bar_numbers.filter(|_| beats_per_bar == crate::beatgrid::DEFAULT_BEATS_PER_BAR);

    let bar_starts = phrase_mel.as_ref().map(|log_mel| {
        let chroma = Array2::from_shape_fn((chroma_frames.len(), n_frames), |(r, c)| {
            chroma_frames[r][c]
        });
        // Too few beats for a phrase period: the kick decides.
        let frames_per_beat = 60.0 * sr as f64 / hop_length as f64 / bpm as f64;
        let tracked = &beats[..n_tracked];
        if let Some(numbers) = &bar_numbers {
            return crate::beatgrid::four_bar_blocks(
                tracked,
                numbers,
                log_mel.view(),
                chroma.view(),
                sr,
            );
        }
        crate::beatgrid::detect_downbeats_phrase(
            tracked,
            &crate::beatgrid::beat_numbers(tracked, frames_per_beat),
            log_mel.view(),
            chroma.view(),
            sr,
            beats_per_bar,
        )
        .unwrap_or_else(|| crate::beatgrid::BarStarts {
            downbeats: crate::beatgrid::detect_downbeats_low_mid(
                tracked,
                low_env_padded.view(),
                mid_env_padded.view(),
                beats_per_bar,
            ),
            four_bar_starts: None,
        })
    });
    let beat_times_sec = wants_grid.then(|| {
        let frame_sec = hop_length as f64 / f64::from(sr);
        beat_positions.reported.iter().map(|t| t * frame_sec).collect::<Vec<f64>>()
    });
    let (grid_offset_sec, grid_stability) = if wants_grid {
        (
            Some(crate::beatgrid::grid_offset(&beats, sr, hop_length)),
            Some(crate::beatgrid::grid_stability_at(&beat_positions.tracked)),
        )
    } else {
        (None, None)
    };

    // ================================================================
    // RHYTHM LEVELS: strength of the eighth-note and one-and-a-half
    // levels relative to the beat (Playlist, Full or a request). Reuses the onset
    // envelope the tempo was estimated from and the reported tempo.
    // ================================================================

    let (rhythm_level_double_ratio, rhythm_level_one_and_half_ratio, rhythm_level_confidence) =
        if config.wants("rhythm_levels") {
            let oenv = oenv_padded
                .as_slice()
                .expect("owned envelope is contiguous");
            let (double, one_and_half, confidence) = rhythm_levels(oenv, bpm, sr, hop_length);
            (double, one_and_half, Some(confidence))
        } else {
            (None, None, None)
        };

    // ================================================================
    // TONAL: chords from fused HPCP, dissonance from fused accumulator
    // ================================================================

    let wants_chords = extended && config.wants("chords");
    let wants_diss = extended && config.wants("dissonance");

    let (chord_sequence, chord_events, chord_change_rate, predominant_chord) =
        if wants_chords && n_frames > 0 {
            let chords = crate::tonal::chords_from_fused_hpcp(
                n_frames,
                &mut hpcp_raw,
                &beats,
                duration_sec,
                sr_f,
                hop_length,
            );
            (
                Some(chords.sequence),
                Some(chords.events),
                Some(chords.change_rate),
                Some(chords.predominant_chord),
            )
        } else {
            (None, None, None, None)
        };

    let dissonance_val = if wants_diss && n_frames > 0 {
        Some(crate::tonal::fused_mean_dissonance(
            dissonance_acc,
            n_frames,
        ))
    } else {
        None
    };

    // ================================================================
    // PERCEPTUAL FEATURES (from already-computed scalars, ~0 extra cost)
    // ================================================================

    let bw_mean = spectral_bandwidth_mean.unwrap_or(0.0);
    let fl_mean = spectral_flatness_mean.unwrap_or(0.0);
    let ro_mean = spectral_rolloff_mean.unwrap_or(0.0);

    let wants_energy = extended && config.wants("energy");
    let wants_dance = extended && config.wants("danceability");
    let wants_key = extended && config.wants("key");
    let wants_valence = extended && (config.wants("valence") || config.wants("key"));
    let wants_acoustic = extended && config.wants("acousticness");
    // mood (heuristic v1) is extended-gated (needs chroma/key).
    let wants_mood = extended && config.wants("mood");

    let energy = if wants_energy {
        Some(perceptual::energy(
            rms_mean,
            centroid_mean,
            onset_density,
            bw_mean,
        ))
    } else {
        None
    };

    let danceability = if wants_dance {
        Some(perceptual::danceability_heuristic(
            bpm,
            &beats,
            onset_density,
        ))
    } else {
        None
    };

    // Key detection requires chroma (resolved as dependency). mood also needs it.
    let key_result = if wants_key || wants_valence || wants_mood {
        chroma_mean.as_ref().map(|c| perceptual::detect_key(c))
    } else {
        None
    };

    let valence = if config.wants("valence") {
        key_result
            .as_ref()
            .map(|kr| perceptual::valence(kr, bpm, centroid_mean))
    } else {
        None
    };

    let acousticness = if wants_acoustic {
        Some(perceptual::acousticness(
            fl_mean,
            ro_mean,
            centroid_mean,
            onset_density,
        ))
    } else {
        None
    };

    // --- mood (heuristic v1) ---
    // Extended-gated; recomputes energy/danceability internally so it does not
    // depend on whether those fields were also requested. Only the four mood_*
    // fields are emitted — `key`/`valence` stay `None` unless individually wanted.
    let mood = if wants_mood {
        Some(perceptual::mood_scores(
            key_result.as_ref(),
            bpm,
            rms_mean,
            centroid_mean,
            onset_density,
            bw_mean,
            &beats,
            dissonance_val,
            dynamic_range_db,
        ))
    } else {
        None
    };

    let aggression_analysis = match &aggression_crest_db {
        Some(crest_db) => Some(aggression_from_frames(
            crest_db,
            &oenv_padded,
            duration_sec,
            &AggressionRhythm {
                beats: &beats,
                // As in the canonical lane, without the beats carried on by the grid.
                range_free_beats: Some(range_free_beats.as_deref().unwrap_or(&beats[..n_tracked])),
                bpm_raw: tracked_bpm_raw,
                onset_density,
                danceability,
            },
        )?),
        None => None,
    };

    // --- fingerprint ---
    // Opt-in (see FEATURE_REGISTRY): runs only in Full mode or when the caller
    // requested the "fingerprint" feature, so Compact and Playlist
    // pay exactly zero cost. Operates on its own downsampled mono copy of `y`.
    let fingerprint = if config.wants("fingerprint") {
        let fp = crate::fingerprint::compute(y, sr);
        if fp.is_empty() {
            None
        } else {
            Some(fp)
        }
    } else {
        None
    };

    // key_result may also have been computed solely to feed mood; only surface
    // the key fields when key/valence was actually requested (no mood leakage).
    let emit_key = wants_key || wants_valence;
    let (key, key_confidence, key_camelot) = match key_result.as_ref() {
        Some(kr) if emit_key => {
            let (key, confidence, camelot) = perceptual::key_fields(kr);
            (Some(key), Some(confidence), camelot)
        }
        _ => (None, None, None),
    };

    // ================================================================
    // STRUCTURE (opt-in): energy curve + segmentation on the bars of the grid
    // Reuses per-frame RMS/centroid/bandwidth, the mel spectrogram and the bar
    // starts already computed above — no extra decode or FFT pass.
    // ================================================================
    // --- structure ---
    let structure = match (&phrase_mel, &bar_starts) {
        (Some(log_mel), Some(bar_starts))
            if extended && config.wants("structure") && n_frames > 0 =>
        {
            let fps = sr_f / hop_length as Float;
            Some(crate::structure::analyze_structure(
                rms_frames.as_slice().unwrap(),
                centroids.as_slice().unwrap(),
                bandwidths.as_slice().unwrap_or(&[]),
                s_db.view(),
                tables.dct_matrix.view(),
                log_mel.view(),
                crate::onset::mel_bins_below(
                    sr,
                    log_mel.nrows(),
                    crate::structure::LOW_BAND_MAX_HZ,
                ),
                &bar_starts.downbeats,
                &onset_frames,
                fps,
                duration_sec,
            ))
        }
        _ => None,
    };
    let (downbeats, four_bar_starts) = match bar_starts {
        Some(mut starts) if wants_grid => {
            if beats.len() > n_tracked {
                starts.carry_over(&beats, beats_per_bar);
            }
            if let Some(numbers) = &bar_numbers {
                starts.downbeats = crate::beatgrid::first_beats(&beats, numbers);
            }
            (Some(starts.downbeats), starts.four_bar_starts)
        }
        _ => (None, None),
    };

    // ================================================================
    // OPT-IN FEATURES (computed by Full mode or an explicit `features=[...]`
    // request; never by Compact or Playlist — performance-first policy)
    // ================================================================

    // --- silence ---
    // Measured for the beat grid in every mode; reported on request only.
    let wants_silence = config.wants("silence");
    let leading_silence_sec = wants_silence.then_some(leading_silence);
    let trailing_silence_sec = wants_silence.then_some(trailing_silence);

    // --- key candidates ---
    // Requires chroma (resolved as an extended-pass dependency).
    let key_candidates = if config.wants("key_candidates") {
        chroma_mean.as_ref().map(|c| {
            perceptual::detect_key_candidates(c)
                .into_iter()
                .map(|kc| (kc.key, kc.camelot.to_string(), kc.score))
                .collect::<Vec<_>>()
        })
    } else {
        None
    };

    // --- vocalness / instrumentalness (heuristic v2, 0.2.4) ---
    // Mid-band spectral contrast, from the extended pass. Voice and (especially)
    // screamed/broadband vocals fill the ~0.8-5.6 kHz spectral valleys → LOW
    // peak-to-valley contrast → HIGH vocalness; clean solo pitched instruments
    // leave deep valleys → HIGH contrast → LOW vocalness. A lift-only flatness
    // term nudges harsh/broadband material further up. instrumentalness (still
    // the inverse) shares the value; we compute it whenever either is wanted and
    // split the emission. Requires spectral_contrast_mean + spectral_flatness_mean
    // (extended pass) — hence both are extended in FEATURE_REGISTRY. The formula is
    // `crate::vocal::vocalness_heuristic_v2`; the same file keeps the superseded v1.
    let vocalness_val = if config.wants("vocalness") || config.wants("instrumentalness") {
        vocalness_heuristic_v2(
            spectral_contrast_mean.as_deref(),
            spectral_flatness_mean,
            rms_mean,
        )
    } else {
        None
    };
    let vocalness = if config.wants("vocalness") {
        vocalness_val
    } else {
        None
    };
    let instrumentalness = if config.wants("instrumentalness") {
        instrumentalness_from_vocalness(vocalness_val)
    } else {
        None
    };

    let mut result = TrackAnalysis {
        provenance: AnalysisProvenance {
            schema_version: ANALYSIS_SCHEMA_VERSION,
            sample_rate: sr,
            hop_length,
            mode: config.mode,
            requested_features: config.requested_feature_names(),
            bpm_min: config.bpm_min,
            bpm_max: config.bpm_max,
            grid_mode: config.grid_mode,
        },
        duration_sec,
        bpm,
        bpm_raw,
        bpm_confidence,
        bpm_candidates,
        beats,
        onset_frames,
        rms_mean,
        rms_max,
        loudness_lufs,
        dynamic_range_db,
        // --- loudness ---
        true_peak_db: ebu_opt(ebu.true_peak_dbtp),
        replaygain_db: ebu_opt(ebu.integrated_lufs).map(crate::loudness_ext::replaygain_db),
        loudness_curve,
        loudness_momentary_max_db: ebu_opt(ebu.momentary_max_lufs),
        loudness_short_term_max_db: ebu_opt(ebu.short_term_max_lufs),
        loudness_range_lu: ebu_opt(ebu.range_lu),
        // --- end loudness ---
        native_sample_rate: Some(measured.sample_rate),
        native_channels: Some(measured.channels),
        sample_peak_dbfs,
        crest_factor_db,
        crest_factor_frame_mean_db,
        amplitude_envelope,
        amplitude_envelope_hop_sec: wants_envelope
            .then_some(crate::native_dynamics::ENVELOPE_HOP_SEC as Float),
        amplitude_envelope_frame_sec: wants_envelope
            .then_some(crate::native_dynamics::ENVELOPE_FRAME_SEC as Float),
        stereo_side_ratio: stereo.side_ratio,
        stereo_side_ratio_low: stereo.side_ratio_low,
        stereo_correlation_mean: stereo.correlation_mean,
        stereo_correlation_p05: stereo.correlation_p05,
        spectral_centroid_mean: centroid_mean,
        zero_crossing_rate: zcr,
        onset_density,
        spectral_bandwidth_mean,
        spectral_rolloff_mean,
        spectral_flatness_mean,
        spectral_contrast_mean,
        mfcc_mean,
        chroma_mean,
        rms_std,
        rms_delta_mean,
        rms_iqr,
        rms_p10,
        rms_p90,
        zero_crossing_rate_std,
        spectral_centroid_std,
        spectral_centroid_delta_mean,
        spectral_centroid_iqr,
        spectral_bandwidth_std,
        spectral_bandwidth_delta_mean,
        spectral_rolloff_std,
        spectral_rolloff_p10,
        spectral_rolloff_p90,
        spectral_flatness_std,
        spectral_flatness_iqr,
        spectral_flatness_p10,
        spectral_flatness_p90,
        spectral_contrast_std,
        mfcc_std,
        mfcc_delta_mean,
        chroma_std,
        chroma_delta_mean,
        spectral_skewness_mean: shape_means[0],
        spectral_kurtosis_excess_mean: shape_means[1],
        spectral_slope_db_per_octave_mean: shape_means[2],
        spectral_decrease_mean: shape_means[3],
        spectral_flux_mean: texture_means[0],
        spectral_flux_std,
        spectral_crest_mean: texture_means[1],
        spectral_entropy_mean: texture_means[2],
        spectral_irregularity_mean: texture_means[3],
        mel_bands_mean,
        mel_bands_std,
        mel_bands_floor_db,
        tuning_offset_cents,
        tuning_confidence,
        hpss_percussive_ratio,
        tempo_curve,
        tempo_variability,
        time_signature,
        time_signature_confidence,
        chord_sequence,
        chord_events,
        chord_change_rate,
        predominant_chord,
        dissonance: dissonance_val,
        energy,
        danceability,
        key,
        key_confidence,
        key_camelot,
        valence,
        acousticness,
        // Filled below when the similarity embedding is wanted.
        embedding: None,
        aggression_forcefulness: aggression_analysis
            .as_ref()
            .map(|analysis| analysis.forcefulness),
        // Measured on the channels, so present on both routes of the aggression.
        aggression_harshness: measured.sharpness_roughness.map(|(sharpness, _)| sharpness),
        aggression_tension: measured.sharpness_roughness.map(|(_, roughness)| roughness),
        aggression_rhythm: aggression_analysis.as_ref().map(|analysis| analysis.rhythm),
        // Mood + instrumentalness: heuristic v1 (opt-in), None unless computed.
        mood_happy: mood.as_ref().map(|m| m.happy),
        mood_aggressive: mood.as_ref().map(|m| m.aggressive),
        mood_relaxed: mood.as_ref().map(|m| m.relaxed),
        mood_sad: mood.as_ref().map(|m| m.sad),
        instrumentalness,

        // --- beat grid ---
        grid_offset_sec,
        downbeats,
        four_bar_starts,
        beat_times_sec,
        grid_stability,
        // --- rhythm levels ---
        rhythm_level_double_ratio,
        rhythm_level_one_and_half_ratio,
        rhythm_level_confidence,
        // --- structure ---
        energy_curve: structure.as_ref().map(|s| s.energy_curve.clone()),
        energy_curve_hop_sec: structure.as_ref().map(|s| s.energy_curve_hop_sec),
        segments: structure.as_ref().map(|s| s.segments.clone()),
        intro_end_sec: structure.as_ref().map(|s| s.intro_end_sec),
        outro_start_sec: structure.as_ref().map(|s| s.outro_start_sec),
        energy_level: structure.as_ref().map(|s| s.energy_level),
        // --- silence ---
        leading_silence_sec,
        trailing_silence_sec,
        // --- key candidates ---
        key_candidates,
        // --- vocalness ---
        vocalness,
        // --- fingerprint ---
        fingerprint,
        // --- similarity ---
        embedding_version: None,
        // --- tags ---
        // Populated by analyze_file when requested; analyze_signal has no file.
        tags: None,
    };

    // --- similarity ---
    // Populate the hand-crafted similarity vector only when opted in (Full mode
    // or `features=["embedding"]`). This keeps compact/playlist unchanged
    // and adds near-zero cost (the vector is assembled from features already
    // computed above). A future ML embedding can replace `embed` behind the same
    // version field.
    if config.wants("embedding") {
        let emb = crate::similarity::embed(&result);
        result.embedding = Some(emb);
        result.embedding_version = Some(crate::similarity::SIMILARITY_VERSION);
    }

    // Aggression reuses computed components, but only explicitly requested
    // groups belong in the returned TrackAnalysis.
    if config.needs_aggression() {
        suppress_internal_embedding_components(&mut result, config);
    } else if config.features.is_some() {
        suppress_unrequested_spectral_summaries(&mut result, config);
        // Computed for mood even when not requested (see `AnalysisConfig::wants`).
        if !config.emits("dissonance") {
            result.dissonance = None;
        }
    }

    Ok(result)
}

/// Drop the spectral summaries the extended pass computed but nobody requested.
///
/// The pass computes all six for its own features (`energy`, `key`,
/// `vocalness`, ...); only the groups the caller named belong in the result.
fn suppress_unrequested_spectral_summaries(result: &mut TrackAnalysis, config: &AnalysisConfig) {
    if !config.emits("bandwidth") {
        result.spectral_bandwidth_mean = None;
        result.spectral_bandwidth_std = None;
        result.spectral_bandwidth_delta_mean = None;
    }
    if !config.emits("rolloff") {
        result.spectral_rolloff_mean = None;
        result.spectral_rolloff_std = None;
        result.spectral_rolloff_p10 = None;
        result.spectral_rolloff_p90 = None;
    }
    if !config.emits("flatness") {
        result.spectral_flatness_mean = None;
        result.spectral_flatness_std = None;
        result.spectral_flatness_iqr = None;
        result.spectral_flatness_p10 = None;
        result.spectral_flatness_p90 = None;
    }
    if !config.emits("contrast") {
        result.spectral_contrast_mean = None;
        result.spectral_contrast_std = None;
    }
    if !config.emits("mfcc") {
        result.mfcc_mean = None;
        result.mfcc_std = None;
        result.mfcc_delta_mean = None;
    }
    if !config.emits("chroma") {
        result.chroma_mean = None;
        result.chroma_std = None;
        result.chroma_delta_mean = None;
    }
    if !config.emits("spectral_shape") {
        result.spectral_skewness_mean = None;
        result.spectral_kurtosis_excess_mean = None;
        result.spectral_slope_db_per_octave_mean = None;
        result.spectral_decrease_mean = None;
    }
    if !config.emits("spectral_texture") {
        result.spectral_flux_mean = None;
        result.spectral_flux_std = None;
        result.spectral_crest_mean = None;
        result.spectral_entropy_mean = None;
        result.spectral_irregularity_mean = None;
    }
    if !config.emits("mel_bands") {
        result.mel_bands_mean = None;
        result.mel_bands_std = None;
        result.mel_bands_floor_db = None;
    }
    if !config.emits("tuning") {
        result.tuning_offset_cents = None;
        result.tuning_confidence = None;
    }
}

fn suppress_internal_embedding_components(result: &mut TrackAnalysis, config: &AnalysisConfig) {
    suppress_unrequested_spectral_summaries(result, config);
    if !config.emits("chords") {
        result.chord_sequence = None;
        result.chord_events = None;
        result.chord_change_rate = None;
        result.predominant_chord = None;
    }
    if !config.emits("dissonance") {
        result.dissonance = None;
    }
    if !config.emits("energy") {
        result.energy = None;
    }
    if !config.emits("danceability") {
        result.danceability = None;
    }
    if !config.emits("key") && !config.emits("valence") {
        result.key = None;
        result.key_confidence = None;
        result.key_camelot = None;
    }
    if !config.emits("valence") {
        result.valence = None;
    }
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
