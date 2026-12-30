#!/usr/bin/env python3
"""Does every toolbox function of the package work on real tracks?

    .venv/Scripts/python.exe tests/python/test_toolbox.py                    every function
    .venv/Scripts/python.exe tests/python/test_toolbox.py beat_track rms     only these, with the value of every track
    .venv/Scripts/python.exe tests/python/test_toolbox.py --module FOLDER    another build of the package

Run it by hand: it is no part of run_python_tests.py or of the gate. "works" counts the tracks on which the call ended
without an error and returned a result of ordinary numbers; `yin` and `pyin` may also find no pitch, and a pad mode that
`stft` does not have may be refused. Beside it stands what Sonara returned and what the function
of the same name in librosa returned for the same sound: the number itself, or the mean size of the numbers in an array;
for many tracks the median. The values are only shown: nothing judges them and nothing compares them with the gate.
Functions with a namesake in the track analysis run on the whole track, the others on ten seconds from its second
minute. The tracks are those of scripts/tracks.json (not in git); nothing else is read from that file. It exits with 1
when a function does not work on every track or has no line. The functions Python does not have are in
sonara/tests/toolbox.rs.
"""
import importlib.util, json, os, pickle, re, shutil, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PYTHON = str(ROOT / ".venv/Scripts/python.exe")
ADPCM = str(ROOT / "tests/fixtures/fallback-adpcm-ima.wav")
TRACKS = ROOT / "scripts/tracks.json"
SR, START, SECONDS = 22050, 60, 10
HARM = [1.0, 2.0, 3.0]
f32 = lambda x: np.asarray(x, np.float32)

# name: call on (s = sonara, i = inputs)
CALLS = {
    "to_mono": lambda s, i: s.to_mono(i.native),
    "resample": lambda s, i: s.resample(i.native_mono, orig_sr=i.rate, target_sr=SR),
    "get_duration": lambda s, i: s.get_duration(i.path),
    "get_samplerate": lambda s, i: s.get_samplerate(i.path),
    "stream_with_resample, own rate": lambda s, i: joined(s.stream_with_resample(i.path, target_sr=i.rate))[START * i.rate:][:SECONDS * i.rate],
    "stream_with_resample, 22050": lambda s, i: joined(s.stream_with_resample(i.path)),
    "istft after phase_vocoder, 1.3": lambda s, i: s.istft(s.phase_vocoder(s.stft(i.y), rate=1.3)),
    "istft, length + 5000": lambda s, i: s.istft(s.stft(i.y), length=len(i.y) + 5000),
    "stft, pad_mode=symmetric": lambda s, i: s.stft(i.y, pad_mode="symmetric"),
    "onset_detect, backtrack": lambda s, i: s.onset_detect(y=i.whole, backtrack=True),
    "note_to_midi, signs": lambda s, i: [s.note_to_midi(n.replace("#", "\u266f")) for n in i.notes],
    "get_duration, ADPCM": lambda s, i: s.get_duration(ADPCM),
    "db_to_power": lambda s, i: s.db_to_power(i.P_db),
    "db_to_amplitude": lambda s, i: s.db_to_amplitude(i.P_db),
    "griffinlim": lambda s, i: s.griffinlim(i.M, n_iter=32),
    "pcen, defaults": lambda s, i: s.pcen(i.P),
    "perceptual_weighting": lambda s, i: s.perceptual_weighting(i.P_db[1:], i.F[1:]),
    "icqt": lambda s, i: s.icqt(s.cqt(i.y)),
    "griffinlim_cqt": lambda s, i: s.griffinlim_cqt(abs(s.cqt(i.y)), n_iter=2),
    "pitch_tuning": lambda s, i: s.pitch_tuning([float(x) for x in i.pitches]),
    "salience": lambda s, i: s.salience(i.M, i.F, harmonics=[1, 2, 3]),
    "interp_harmonics": lambda s, i: s.interp_harmonics(i.M, i.F, harmonics=HARM),
    "f0_harmonics": lambda s, i: s.f0_harmonics(i.M, i.F, i.f0, harmonics=HARM),
    "note_to_midi": lambda s, i: [s.note_to_midi(n) for n in i.notes],
    "fourier_tempo_frequencies": lambda s, i: s.fourier_tempo_frequencies(),
    "blocks_to_samples": lambda s, i: s.blocks_to_samples([0, 3, 700], block_length=16 * 512),
    "blocks_to_time": lambda s, i: s.blocks_to_time([0, 3, 700], block_length=16 * 512),
    "frequency_weighting": lambda s, i: [s.frequency_weighting(i.F[1:], kind=k) for k in "ABCD"],
    "multi_frequency_weighting": lambda s, i: s.multi_frequency_weighting(i.F[1:], list("ABCD")),
    "mela_to_degrees": lambda s, i: s.mela_to_degrees(29),
    "interval_frequencies": lambda s, i: s.interval_frequencies(36, fmin=32.7, intervals=i.ratios),
    "plimit_intervals": lambda s, i: s.plimit_intervals(),
    "onset_strength_method flux": lambda s, i: s.onset_strength_method(i.y),
    "onset_strength_method energy": lambda s, i: s.onset_strength_method(i.y, method="energy"),
    "onset_strength_method complex": lambda s, i: s.onset_strength_method(i.y, method="complex"),
    "onset_strength_method phase": lambda s, i: s.onset_strength_method(i.y, method="phase"),
    "tempo_curve": lambda s, i: s.tempo_curve(i.beats),
    "tempo_variability": lambda s, i: s.tempo_variability(s.tempo_curve(i.beats)),
    "metrogram": lambda s, i: s.feature.metrogram(onset_envelope=s.onset_strength(i.y)),
    "detect_time_signature": lambda s, i: s.feature.detect_time_signature(s.feature.metrogram(y=i.whole))[0],
    "trim": lambda s, i: s.trim(i.faded, top_db=40.0)[0],
    "split": lambda s, i: s.split(i.gated, top_db=30.0),
    "split_with_constraints": lambda s, i: s.split_with_constraints(i.gated, top_db=30.0, min_silence_duration=0.1, min_signal_duration=0.15),
    "melody_separate": lambda s, i: s.melody_separate(i.y[:3 * SR])[0],
    "hpcp": lambda s, i: s.hpcp(i.P, i.F),
    "chords_from_beats": lambda s, i: s.chords_from_beats(i.H, [20, 90, 200, 330]),
    "chords_from_frames": lambda s, i: s.chords_from_frames(i.H, segment_frames=10),
    "chord_descriptors": lambda s, i: s.chord_descriptors(s.chords_from_frames(i.H), SECONDS)["predominant_chord"],
    "dissonance": lambda s, i: s.dissonance(abs(s.stft(i.whole)) ** 2, i.F),
    "load": lambda s, i: s.load(i.path, offset=float(START), duration=float(SECONDS))[0],
    "load, own rate": lambda s, i: s.load(i.path, sr=0, offset=float(START), duration=float(SECONDS))[0],
    "stft": lambda s, i: s.stft(i.y),
    "istft": lambda s, i: s.istft(s.stft(i.y), length=len(i.y)),
    "phase_vocoder": lambda s, i: s.phase_vocoder(s.stft(i.y), rate=1.3),
    "magphase": lambda s, i: s.magphase(i.D)[0],
    "power_to_db": lambda s, i: s.power_to_db(i.P),
    "amplitude_to_db": lambda s, i: s.amplitude_to_db(i.M),
    "cqt": lambda s, i: abs(s.cqt(i.y)),
    "vqt": lambda s, i: abs(s.vqt(i.y)),
    "hybrid_cqt": lambda s, i: abs(s.hybrid_cqt(i.y)),
    "pseudo_cqt": lambda s, i: s.pseudo_cqt(i.y),
    "yin": lambda s, i: s.yin(i.y, fmin=65.0, fmax=2000.0),
    "pyin": lambda s, i: s.pyin(i.y[:5 * SR], fmin=65.0, fmax=2000.0)[0],
    "piptrack": lambda s, i: s.piptrack(i.y)[0],
    "estimate_tuning": lambda s, i: 100 * s.estimate_tuning(y=i.whole),
    "melspectrogram": lambda s, i: s.melspectrogram(y=i.whole),
    "mfcc": lambda s, i: s.mfcc(y=i.whole),
    "mel": lambda s, i: s.mel(),
    "pitch_to_chroma": lambda s, i: s.pitch_to_chroma(252, bins_per_octave=36),
    "chroma_stft": lambda s, i: s.chroma_stft(y=i.whole),
    "chroma_cqt": lambda s, i: s.chroma_cqt(y=i.y),
    "chroma_cens": lambda s, i: s.chroma_cens(y=i.y),
    "chroma_vqt": lambda s, i: s.chroma_vqt(y=i.y, intervals="ji5"),
    "tonnetz": lambda s, i: s.tonnetz(y=i.y),
    "spectral_centroid": lambda s, i: s.spectral_centroid(y=i.whole),
    "rms": lambda s, i: s.rms(y=i.whole),
    "rms, from a spectrogram": lambda s, i: s.rms(S=i.P),
    "onset_strength": lambda s, i: s.onset_strength(i.y),
    "onset_detect": lambda s, i: s.onset_detect(y=i.whole),
    "beat_track": lambda s, i: s.beat_track(y=i.whole, bpm_min=70, bpm_max=180)[0],
    "tempo": lambda s, i: s.feature.tempo(y=i.whole),
    "dissonance_from_peaks": lambda s, i: s.dissonance_from_peaks(*i.peaks),
    "autocorrelate": lambda s, i: s.autocorrelate(i.y, max_size=2000),
    "lpc": lambda s, i: s.lpc(i.y[:4000], order=8),
    "zero_crossings": lambda s, i: s.zero_crossings(i.whole),
    "mu_compress": lambda s, i: s.mu_compress(np.clip(i.y, -1, 1)),
    "mu_expand": lambda s, i: s.mu_expand(np.clip(i.y, -1, 1)),
    "tone": lambda s, i: s.tone(440.0, length=10 * SR),
    "chirp": lambda s, i: s.chirp(fmin=100.0, fmax=1000.0, length=10 * SR),
    "clicks": lambda s, i: s.clicks(times=[0.1, 0.5]),
    "A_weighting": lambda s, i: s.A_weighting(i.F[1:]),
    "B_weighting": lambda s, i: s.B_weighting(i.F[1:]),
    "C_weighting": lambda s, i: s.C_weighting(i.F[1:]),
    "D_weighting": lambda s, i: s.D_weighting(i.F[1:]),
    "Z_weighting": lambda s, i: s.Z_weighting(i.F[1:]),
    "hz_to_mel": lambda s, i: [s.hz_to_mel(f) for f in i.hz],
    "mel_to_hz": lambda s, i: [s.mel_to_hz(f) for f in i.mels],
    "hz_to_midi": lambda s, i: [s.hz_to_midi(f) for f in i.hz],
    "midi_to_hz": lambda s, i: [s.midi_to_hz(f) for f in i.midi],
    "hz_to_note": lambda s, i: [s.hz_to_note(f) for f in i.hz],
    "midi_to_note": lambda s, i: [s.midi_to_note(f) for f in i.midi],
    "note_to_hz": lambda s, i: [s.note_to_hz(n) for n in i.notes],
    "hz_to_octs": lambda s, i: [s.hz_to_octs(f) for f in i.hz],
    "octs_to_hz": lambda s, i: [s.octs_to_hz(f) for f in (0.5, 4.0, 7.3)],
    "A4_to_tuning": lambda s, i: [s.A4_to_tuning(f) for f in (435.0, 440.0, 442.5)],
    "tuning_to_A4": lambda s, i: [s.tuning_to_A4(f) for f in (-0.2, 0.0, 0.1)],
    "fft_frequencies": lambda s, i: s.fft_frequencies(),
    "mel_frequencies": lambda s, i: s.mel_frequencies(),
    "cqt_frequencies": lambda s, i: s.cqt_frequencies(84),
    "tempo_frequencies": lambda s, i: s.tempo_frequencies(384)[1:],
    "frames_to_samples": lambda s, i: s.frames_to_samples(i.beats),
    "frames_to_time": lambda s, i: s.frames_to_time(i.beats),
    "samples_to_frames": lambda s, i: s.samples_to_frames(i.samples),
    "samples_to_time": lambda s, i: s.samples_to_time(i.samples),
    "time_to_frames": lambda s, i: s.time_to_frames(i.times),
    "time_to_samples": lambda s, i: s.time_to_samples(i.times),
    "blocks_to_frames": lambda s, i: s.blocks_to_frames([0, 3, 700], block_length=16 * 512),
    "samples_like": lambda s, i: s.samples_like(431),
    "times_like": lambda s, i: s.times_like(431),
    "key_to_degrees": lambda s, i: s.key_to_degrees("A:min"),
    "key_to_notes": lambda s, i: s.key_to_notes("A:min"),
    "fifths_to_note": lambda s, i: [s.fifths_to_note(k) for k in range(7)],
    "pythagorean_intervals": lambda s, i: s.pythagorean_intervals(),
    "interval_to_fjs": lambda s, i: [s.interval_to_fjs(x) for x in (1.0, 1.5, 4 / 3, 1.25, 1.2)],
    "hz_to_fjs": lambda s, i: [s.hz_to_fjs(261.63 * x) for x in (1.0, 1.5, 4 / 3, 1.25, 1.2)],
    "hz_to_svara_h": lambda s, i: [s.hz_to_svara_h(f) for f in i.hz],
    "midi_to_svara_h": lambda s, i: [s.midi_to_svara_h(float(m)) for m in range(48, 84)],
    "note_to_svara_h": lambda s, i: [s.note_to_svara_h(n) for n in ("C4", "D4", "G4", "A3")],
    "hz_to_svara_c": lambda s, i: [s.hz_to_svara_c(f) for f in i.hz],
    "midi_to_svara_c": lambda s, i: [s.midi_to_svara_c(float(m)) for m in range(48, 84)],
    "note_to_svara_c": lambda s, i: [s.note_to_svara_c(n) for n in ("C4", "D4", "G4", "A3")],
    "mela_to_svara": lambda s, i: s.mela_to_svara(29),
    "thaat_to_degrees": lambda s, i: s.thaat_to_degrees("Bhairav"),
    "list_mela": lambda s, i: s.list_mela(),
    "list_thaat": lambda s, i: s.list_thaat(),
    "checkerboard_kernel": lambda s, i: s.checkerboard_kernel(33),
    "diagonal_filter": lambda s, i: s.diagonal_filter("hann", 15, slope=1.5),
    "delta": lambda s, i: s.delta(i.H),
    "stack_memory": lambda s, i: s.stack_memory(i.H, n_steps=3, delay=2),
    "diagonal_convolve": lambda s, i: s.diagonal_convolve(s.recurrence_matrix(i.H[:, ::4], mode="affinity"), s.checkerboard_kernel(9)),
    "recurrence_novelty": lambda s, i: s.recurrence_novelty(s.recurrence_matrix(i.H[:, ::4], mode="affinity"), kernel_size=17),
    "agglomerative": lambda s, i: s.agglomerative(i.H, 6),
    "subsegment": lambda s, i: s.subsegment(i.H, [0, 100, 200, 300], n_segments=2),
    "recurrence_matrix": lambda s, i: s.recurrence_matrix(i.H[:, ::4], mode="affinity"),
    "cross_similarity": lambda s, i: s.cross_similarity(i.H[:, ::4], i.H[:, 1::4], mode="affinity"),
    "recurrence_to_lag": lambda s, i: s.recurrence_to_lag(s.recurrence_matrix(i.H[:, ::8], mode="affinity")),
    "lag_to_recurrence": lambda s, i: s.lag_to_recurrence(s.recurrence_to_lag(s.recurrence_matrix(i.H[:, ::8], mode="affinity"))),
    "timelag_filter": lambda s, i: s.timelag_filter(s.recurrence_matrix(i.H[:, ::8], mode="affinity"), lambda x: x),
    "path_enhance": lambda s, i: s.path_enhance(s.recurrence_matrix(i.H[:, ::8], mode="affinity"), 9),
    "shear": lambda s, i: s.shear(s.recurrence_matrix(i.H[:, ::8], mode="affinity")),
    "fill_off_diagonal": lambda s, i: s.fill_off_diagonal(s.recurrence_matrix(i.H[:, ::8], mode="affinity"), radius=0.25, value=0.0),
    "dtw": lambda s, i: s.dtw(1.0 - s.recurrence_matrix(i.H[:, ::8], mode="affinity"))[0],
    "dtw_backtracking": lambda s, i: s.dtw_backtracking(s.dtw(1.0 - s.recurrence_matrix(i.H[:, ::8], mode="affinity"))[0]),
    "path_to_steps": lambda s, i: s.path_to_steps(s.dtw(1.0 - s.recurrence_matrix(i.H[:, ::8], mode="affinity"))[1]),
    "rqa": lambda s, i: s.rqa(s.recurrence_matrix(i.H[:, ::8], mode="affinity"))[0],
    "viterbi": lambda s, i: s.viterbi(np.log(np.clip(i.H[:4, :40], 1e-6, 1.0)), np.log(s.transition_loop(4, 0.8) + 1e-6)),
    "viterbi_discriminative": lambda s, i: s.viterbi_discriminative(np.log(np.clip(i.H[:4, :40], 1e-6, 1.0)), np.log(s.transition_loop(4, 0.8) + 1e-6)),
    "viterbi_binary": lambda s, i: s.viterbi_binary(np.log(np.clip(i.H[:2, :40], 1e-6, 1.0)), np.log(s.transition_loop(2, 0.8) + 1e-6)),
    "transition_uniform": lambda s, i: s.transition_uniform(4),
    "transition_loop": lambda s, i: s.transition_loop(4, 0.8),
    "transition_cycle": lambda s, i: s.transition_cycle(4, 0.8),
    "transition_local": lambda s, i: s.transition_local(5, 3),
    "tempogram": lambda s, i: s.feature.tempogram(y=i.whole),
    "fourier_tempogram": lambda s, i: abs(s.feature.fourier_tempogram(y=i.whole)),
    "hybrid_tempogram": lambda s, i: s.feature.hybrid_tempogram(y=i.whole),
    "tempogram_ratio": lambda s, i: s.feature.tempogram_ratio(s.feature.tempogram(y=i.whole)),
    "plp": lambda s, i: s.plp(i.y),
    "onset_strength_multi": lambda s, i: s.onset_strength_multi(i.y, max_size=3, detrend=True),
    "peak_pick": lambda s, i: s.peak_pick(s.onset_strength(i.y), delta=0.1, method="dp_value"),
    "frequency_filterbank": lambda s, i: s.frequency_filterbank(i.F, [100.0, 200.0, 400.0, 800.0]),
    "logfrequency": lambda s, i: s.logfrequency(bins_per_octave=24),
    "pitch_filterbank": lambda s, i: s.pitch_filterbank(),
    "logfrequency_spectrogram": lambda s, i: s.feature.logfrequency_spectrogram(y=i.y, bins_per_octave=24),
    "pitch_spectrogram": lambda s, i: s.feature.pitch_spectrogram(y=i.y),
    "pitch_basis": lambda s, i: s.pitch_basis(),
    "semitone_filterbank": lambda s, i: s.semitone_filterbank()[1],
    "hpss": lambda s, i: s.decompose.hpss(i.M)[0],
    "decompose_nmf": lambda s, i: s.decompose.decompose_nmf(i.P[:64, :32], n_components=4, n_iter=20)[0],
    "pitch_nmf": lambda s, i: s.decompose.pitch_nmf(i.M[:, :32], max_iter=20)[1],
    "nn_filter": lambda s, i: s.decompose.nn_filter(i.H[:, ::2], aggregate="median"),
    "iirt": lambda s, i: s.iirt(i.y),
}

# The same with librosa, where it has such a function
LIBROSA = {
    "to_mono": lambda L, sf, i: i.native.mean(0),
    "resample": lambda L, sf, i: i.y,
    "get_duration": lambda L, sf, i: sf.info(i.path).duration,
    "get_samplerate": lambda L, sf, i: i.rate,
    "stream_with_resample, own rate": lambda L, sf, i: i.native_mono,
    "stream_with_resample, 22050": lambda L, sf, i: i.whole,
    "istft after phase_vocoder, 1.3": lambda L, sf, i: L.istft(L.phase_vocoder(i.D, rate=1.3)),
    "istft, length + 5000": lambda L, sf, i: L.istft(i.D, length=len(i.y) + 5000),
    "stft, pad_mode=symmetric": lambda L, sf, i: L.stft(i.y, pad_mode="symmetric"),
    "onset_detect, backtrack": lambda L, sf, i: L.onset.onset_detect(y=i.whole, sr=SR, backtrack=True),
    "note_to_midi, signs": lambda L, sf, i: L.note_to_midi(i.notes),
    "get_duration, ADPCM": lambda L, sf, i: sf.info(ADPCM).duration,
    "db_to_power": lambda L, sf, i: L.db_to_power(i.P_db),
    "db_to_amplitude": lambda L, sf, i: L.db_to_amplitude(i.P_db),
    "griffinlim": lambda L, sf, i: L.griffinlim(i.M, n_iter=32, momentum=0, rng=0),
    "pcen, defaults": lambda L, sf, i: L.pcen(i.P, sr=SR),
    "perceptual_weighting": lambda L, sf, i: L.perceptual_weighting(i.P, i.F)[1:],
    "icqt": lambda L, sf, i: L.icqt(L.cqt(i.y, sr=SR), sr=SR),
    "griffinlim_cqt": lambda L, sf, i: L.griffinlim_cqt(abs(L.cqt(i.y, sr=SR)), sr=SR, n_iter=2, momentum=0, rng=0),
    "pitch_tuning": lambda L, sf, i: L.pitch_tuning(i.pitches),
    "salience": lambda L, sf, i: 3 * L.salience(i.M, freqs=i.F, harmonics=[1, 2, 3], filter_peaks=False, fill_value=0),
    "interp_harmonics": lambda L, sf, i: L.interp_harmonics(i.M, freqs=i.F, harmonics=HARM),
    "f0_harmonics": lambda L, sf, i: L.f0_harmonics(i.M, f0=i.f0.astype(float), freqs=i.F, harmonics=HARM),
    "note_to_midi": lambda L, sf, i: L.note_to_midi(i.notes),
    "fourier_tempo_frequencies": lambda L, sf, i: L.fourier_tempo_frequencies(sr=SR, hop_length=512, win_length=384),
    "blocks_to_samples": lambda L, sf, i: L.blocks_to_samples([0, 3, 700], block_length=16, hop_length=512),
    "blocks_to_time": lambda L, sf, i: L.blocks_to_time([0, 3, 700], block_length=16, hop_length=512, sr=SR),
    "frequency_weighting": lambda L, sf, i: L.multi_frequency_weighting(i.F[1:], kinds="ABCD", min_db=None),
    "multi_frequency_weighting": lambda L, sf, i: L.multi_frequency_weighting(i.F[1:], kinds="ABCD", min_db=None),
    "mela_to_degrees": lambda L, sf, i: L.mela_to_degrees(29),
    "interval_frequencies": lambda L, sf, i: L.interval_frequencies(36, fmin=32.7, intervals="pythagorean"),
    "plimit_intervals": lambda L, sf, i: L.plimit_intervals(primes=[3, 5]),
    "onset_strength_method flux": lambda L, sf, i: L.onset.onset_strength(y=i.y, sr=SR),
    "trim": lambda L, sf, i: L.effects.trim(i.faded, top_db=40)[0],
    "split": lambda L, sf, i: L.effects.split(i.gated, top_db=30),
    "load": lambda L, sf, i: i.y,
    "load, own rate": lambda L, sf, i: i.native_mono,
    "stft": lambda L, sf, i: i.D,
    "istft": lambda L, sf, i: i.y,
    "phase_vocoder": lambda L, sf, i: L.phase_vocoder(i.D, rate=1.3),
    "magphase": lambda L, sf, i: i.M,
    "power_to_db": lambda L, sf, i: L.power_to_db(i.P),
    "amplitude_to_db": lambda L, sf, i: L.amplitude_to_db(i.M),
    "cqt": lambda L, sf, i: L.cqt(i.y, sr=SR),
    "vqt": lambda L, sf, i: L.vqt(i.y, sr=SR, gamma=0),
    "hybrid_cqt": lambda L, sf, i: L.hybrid_cqt(i.y, sr=SR),
    "pseudo_cqt": lambda L, sf, i: L.pseudo_cqt(i.y, sr=SR),
    "yin": lambda L, sf, i: L.yin(i.y, fmin=65, fmax=2000, sr=SR),
    "pyin": lambda L, sf, i: L.pyin(i.y[:5 * SR], fmin=65, fmax=2000, sr=SR)[0],
    "piptrack": lambda L, sf, i: L.piptrack(y=i.y, sr=SR)[0],
    "estimate_tuning": lambda L, sf, i: 100 * L.estimate_tuning(y=i.whole, sr=SR),
    "melspectrogram": lambda L, sf, i: L.feature.melspectrogram(y=i.whole, sr=SR),
    "mfcc": lambda L, sf, i: L.feature.mfcc(y=i.whole, sr=SR),
    "mel": lambda L, sf, i: L.filters.mel(sr=SR, n_fft=2048),
    "pitch_to_chroma": lambda L, sf, i: L.filters.pitch_to_chroma(252, bins_per_octave=36),
    "chroma_stft": lambda L, sf, i: L.feature.chroma_stft(y=i.whole, sr=SR, tuning=0),
    "chroma_cqt": lambda L, sf, i: L.feature.chroma_cqt(y=i.y, sr=SR, tuning=0),
    "chroma_cens": lambda L, sf, i: L.feature.chroma_cens(y=i.y, sr=SR, tuning=0),
    "chroma_vqt": lambda L, sf, i: L.feature.chroma_vqt(y=i.y, sr=SR, intervals="ji5", tuning=0),
    "tonnetz": lambda L, sf, i: L.feature.tonnetz(y=i.y, sr=SR),
    "spectral_centroid": lambda L, sf, i: L.feature.spectral_centroid(y=i.whole, sr=SR),
    "rms": lambda L, sf, i: L.feature.rms(y=i.whole),
    "rms, from a spectrogram": lambda L, sf, i: L.feature.rms(S=i.M),
    "onset_strength": lambda L, sf, i: L.onset.onset_strength(y=i.y, sr=SR),
    "onset_detect": lambda L, sf, i: L.onset.onset_detect(y=i.whole, sr=SR),
    "beat_track": lambda L, sf, i: L.beat.beat_track(y=i.whole, sr=SR)[0],
    "tempo": lambda L, sf, i: L.feature.tempo(y=i.whole, sr=SR)[0],
    "autocorrelate": lambda L, sf, i: L.autocorrelate(i.y, max_size=2000),
    "lpc": lambda L, sf, i: L.lpc(i.y[:4000], order=8),
    "zero_crossings": lambda L, sf, i: L.zero_crossings(i.whole, pad=False),
    "mu_compress": lambda L, sf, i: L.mu_compress(np.clip(i.y, -1, 1), quantize=False),
    "mu_expand": lambda L, sf, i: L.mu_expand(np.clip(i.y, -1, 1), quantize=False),
    "tone": lambda L, sf, i: L.tone(440, sr=SR, length=10 * SR),
    "chirp": lambda L, sf, i: L.chirp(fmin=100, fmax=1000, sr=SR, length=10 * SR, linear=True),
    "clicks": lambda L, sf, i: L.clicks(times=[0.1, 0.5], sr=SR, length=SR),
    "A_weighting": lambda L, sf, i: L.A_weighting(i.F[1:], min_db=None),
    "B_weighting": lambda L, sf, i: L.B_weighting(i.F[1:], min_db=None),
    "C_weighting": lambda L, sf, i: L.C_weighting(i.F[1:], min_db=None),
    "D_weighting": lambda L, sf, i: L.D_weighting(i.F[1:], min_db=None),
    "Z_weighting": lambda L, sf, i: np.zeros(1024),
    "hz_to_mel": lambda L, sf, i: L.hz_to_mel(np.array(i.hz)),
    "mel_to_hz": lambda L, sf, i: L.mel_to_hz(np.array(i.mels)),
    "hz_to_midi": lambda L, sf, i: L.hz_to_midi(np.array(i.hz)),
    "midi_to_hz": lambda L, sf, i: L.midi_to_hz(np.array(i.midi)),
    "hz_to_note": lambda L, sf, i: [L.hz_to_note(f, unicode=False) for f in i.hz],
    "midi_to_note": lambda L, sf, i: [L.midi_to_note(f, unicode=False) for f in i.midi],
    "note_to_hz": lambda L, sf, i: L.note_to_hz(i.notes),
    "hz_to_octs": lambda L, sf, i: L.hz_to_octs(np.array(i.hz)),
    "octs_to_hz": lambda L, sf, i: L.octs_to_hz(np.array([0.5, 4.0, 7.3])),
    "A4_to_tuning": lambda L, sf, i: L.A4_to_tuning(np.array([435.0, 440.0, 442.5])),
    "tuning_to_A4": lambda L, sf, i: L.tuning_to_A4(np.array([-0.2, 0.0, 0.1])),
    "fft_frequencies": lambda L, sf, i: L.fft_frequencies(sr=SR, n_fft=2048),
    "mel_frequencies": lambda L, sf, i: L.mel_frequencies(n_mels=128, fmin=0, fmax=11025),
    "cqt_frequencies": lambda L, sf, i: L.cqt_frequencies(84, fmin=L.note_to_hz("C1")),
    "tempo_frequencies": lambda L, sf, i: L.tempo_frequencies(384, sr=SR, hop_length=512)[1:],
    "frames_to_samples": lambda L, sf, i: L.frames_to_samples(i.beats),
    "frames_to_time": lambda L, sf, i: L.frames_to_time(i.beats, sr=SR),
    "samples_to_frames": lambda L, sf, i: L.samples_to_frames(i.samples),
    "samples_to_time": lambda L, sf, i: L.samples_to_time(i.samples, sr=SR),
    "time_to_frames": lambda L, sf, i: L.time_to_frames(i.times, sr=SR),
    "time_to_samples": lambda L, sf, i: L.time_to_samples(i.times, sr=SR),
    "blocks_to_frames": lambda L, sf, i: L.blocks_to_frames([0, 3, 700], block_length=16),
    "samples_like": lambda L, sf, i: L.samples_like(431),
    "times_like": lambda L, sf, i: L.times_like(431, sr=SR),
    "key_to_degrees": lambda L, sf, i: [(int(d) - 9) % 12 for d in L.key_to_degrees("A:min")],
    "key_to_notes": lambda L, sf, i: [L.key_to_notes("A:min", unicode=False)[d] for d in L.key_to_degrees("A:min")],
    "fifths_to_note": lambda L, sf, i: [L.fifths_to_note(unison="C", fifths=k, unicode=False) for k in range(7)],
    "pythagorean_intervals": lambda L, sf, i: L.pythagorean_intervals(),
    "interval_to_fjs": lambda L, sf, i: [L.interval_to_fjs(x, unicode=False) for x in (1.0, 1.5, 4 / 3, 1.25, 1.2)],
    "hz_to_fjs": lambda L, sf, i: [L.interval_to_fjs(x, unicode=False) for x in (1.0, 1.5, 4 / 3, 1.25, 1.2)],
    "hz_to_svara_h": lambda L, sf, i: [L.hz_to_svara_h(f, Sa=261.63, unicode=False, abbr=False, octave=False) for f in i.hz],
    "midi_to_svara_h": lambda L, sf, i: [L.midi_to_svara_h(m, Sa=60, unicode=False, abbr=False, octave=False) for m in range(48, 84)],
    "note_to_svara_h": lambda L, sf, i: [L.note_to_svara_h(n, Sa="C4", unicode=False, abbr=False, octave=False) for n in ("C4", "D4", "G4", "A3")],
    "mela_to_svara": lambda L, sf, i: [x for d, x in enumerate(L.mela_to_svara(29, unicode=False, abbr=False)) if d in L.mela_to_degrees(29)],
    "thaat_to_degrees": lambda L, sf, i: L.thaat_to_degrees("bhairav"),
    "list_mela": lambda L, sf, i: list(L.list_mela()),
    "list_thaat": lambda L, sf, i: list(L.list_thaat()),
    "diagonal_filter": lambda L, sf, i: L.filters.diagonal_filter("hann", 15, slope=1.5),
    "delta": lambda L, sf, i: L.feature.delta(i.H),
    "stack_memory": lambda L, sf, i: L.feature.stack_memory(i.H, n_steps=3, delay=2),
    "agglomerative": lambda L, sf, i: L.segment.agglomerative(i.H, 6),
    "subsegment": lambda L, sf, i: L.segment.subsegment(i.H, [0, 100, 200, 300], n_segments=2),
    "recurrence_matrix": lambda L, sf, i: L.segment.recurrence_matrix(i.H[:, ::4], mode="affinity"),
    "cross_similarity": lambda L, sf, i: L.segment.cross_similarity(i.H[:, ::4], i.H[:, 1::4], mode="affinity"),
    "recurrence_to_lag": lambda L, sf, i: L.segment.recurrence_to_lag(L.segment.recurrence_matrix(i.H[:, ::8], mode="affinity")),
    "lag_to_recurrence": lambda L, sf, i: L.segment.lag_to_recurrence(L.segment.recurrence_to_lag(L.segment.recurrence_matrix(i.H[:, ::8], mode="affinity"))),
    "path_enhance": lambda L, sf, i: L.segment.path_enhance(L.segment.recurrence_matrix(i.H[:, ::8], mode="affinity"), 9),
    "shear": lambda L, sf, i: L.util.shear(L.segment.recurrence_matrix(i.H[:, ::8], mode="affinity")),
    "dtw": lambda L, sf, i: L.sequence.dtw(C=1.0 - L.segment.recurrence_matrix(i.H[:, ::8], mode="affinity"))[0],
    "rqa": lambda L, sf, i: L.sequence.rqa(L.segment.recurrence_matrix(i.H[:, ::8], mode="affinity"))[0],
    "transition_uniform": lambda L, sf, i: L.sequence.transition_uniform(4),
    "transition_loop": lambda L, sf, i: L.sequence.transition_loop(4, 0.8),
    "transition_cycle": lambda L, sf, i: L.sequence.transition_cycle(4, 0.8),
    "transition_local": lambda L, sf, i: L.sequence.transition_local(5, 3),
    "tempogram": lambda L, sf, i: L.feature.tempogram(y=i.whole, sr=SR),
    "fourier_tempogram": lambda L, sf, i: abs(L.feature.fourier_tempogram(y=i.whole, sr=SR)),
    "tempogram_ratio": lambda L, sf, i: L.feature.tempogram_ratio(tg=L.feature.tempogram(y=i.whole, sr=SR), sr=SR),
    "plp": lambda L, sf, i: L.beat.plp(y=i.y, sr=SR),
    "onset_strength_multi": lambda L, sf, i: L.onset.onset_strength_multi(y=i.y, sr=SR, max_size=3, detrend=True),
}
MAY_REFUSE = {"stft, pad_mode=symmetric"}  # a ValueError that names the argument is an answer
HAS_GAPS = {"yin", "pyin"}  # NaN where a frame has no pitch, on some tracks in all of them


class Inputs(dict):
    __getattr__ = dict.__getitem__


def joined(blocks, step=64 * 512):
    return np.concatenate([b[:step] for b in blocks[:-1]] + [blocks[-1]])


def size(name, v):
    """(works, what to print) of a result."""
    if isinstance(v, str):
        return bool(v), v
    a = np.asarray(v)
    if a.dtype.kind in "US":
        return a.size > 0, " ".join(a.ravel()[:7]) + (" ..." if a.size > 7 else "")
    if a.dtype.kind == "O" or a.size == 0:
        return False, "empty" if a.size == 0 else str(v)[:60]
    ok = np.isfinite(a)
    if name in HAS_GAPS:
        return True, float(np.median(a[ok])) if ok.any() else "no pitch"
    if not ok.all():
        return False, f"{(~ok).sum()} of {a.size} are not numbers"
    if a.ndim == 0:
        return True, float(a)
    if name.startswith("onset_detect") or name.startswith("split"):
        return True, float(len(a))  # how many
    return True, float(np.abs(a).mean())


def child():
    import sonara
    i, wanted = pickle.load(sys.stdin.buffer)
    i = Inputs(i, whole=sonara.load(i["path"])[0])
    out = {}
    for name in chosen(wanted):
        try:
            out[name] = size(name, CALLS[name](sonara, i))
        except BaseException as e:  # a Rust panic is no Exception
            out[name] = (name in MAY_REFUSE and isinstance(e, ValueError), f"{type(e).__name__}: {e}"[:110])
    sys.stdout.buffer.write(pickle.dumps((out, i.whole)))


def chosen(wanted):
    return [n for n in CALLS if not wanted or re.match(r"\w+", n)[0] in wanted]


NAMES = """import inspect, re, sonara
skip = re.compile('analy|augment|similarity|fingerprint|embedding|feature_dep')
print(*sorted({n for m in (sonara, sonara.feature) for n, o in vars(m).items() if callable(o) and not inspect.isclass(o) and n[0] != '_' and not skip.search(n)}))"""


def one(p, wanted, env):
    """What Sonara, in its own Python, and librosa return for one track."""
    import librosa as L, soundfile as sf, warnings
    warnings.simplefilter("ignore")
    rate = sf.info(p).samplerate
    native = sf.read(p, start=START * rate, frames=SECONDS * rate, dtype="float32", always_2d=True)[0].T
    y = f32(L.resample(native.mean(0), orig_sr=rate, target_sr=SR))
    D = L.stft(y); M = f32(abs(D)); P = M ** 2
    pitches, mags = L.piptrack(S=M, sr=SR)
    loud = M[:, M.sum(0).argmax()]; top = np.argsort(loud)[::-1][:50]
    hz = [float(x) for x in np.quantile(pitches[pitches > 0], np.linspace(0.02, 0.98, 40))]
    beats = [int(b) for b in L.beat.beat_track(y=y, sr=SR)[1]]; samples = [b * 512 + 7 for b in beats]
    gate = (np.arange(len(y)) % 11025 < 7000) * 0.995 + 0.005
    fade = np.interp(np.arange(len(y)), [0, 3 * SR, 7 * SR, len(y)], [-90, 0, 0, -90])
    i = dict(path=p, rate=rate, native=np.ascontiguousarray(native), native_mono=native.mean(0), y=y, D=D, M=M, P=P, P_db=f32(L.power_to_db(P)), F=f32(L.fft_frequencies(sr=SR, n_fft=2048)),
             pitches=pitches[mags > np.median(mags[mags > 0])], hz=hz, mels=[float(x) for x in L.hz_to_mel(np.array(hz))], midi=[float(x) for x in L.hz_to_midi(np.array(hz))],
             beats=beats, samples=samples, times=[x / SR for x in samples], peaks=([float(x) for x in top * SR / 2048 + 0.1], [float(x) for x in loud[top]]),
             f0=f32(np.where(np.arange(M.shape[1]) % 2, 220.0, 437.5)), notes=[L.midi_to_note(m, unicode=False) for m in range(12, 128)], ratios=[float(x) for x in L.pythagorean_intervals()],
             gated=f32(y * gate), faded=f32(y * 10 ** (fade / 20)), H=f32(L.feature.chroma_stft(S=P, sr=SR, tuning=0)))
    try:
        run = subprocess.run([PYTHON, __file__, "child"], input=pickle.dumps((i, wanted)), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, timeout=300)
        ours, i["whole"] = pickle.loads(run.stdout)
    except (subprocess.TimeoutExpired, EOFError) as e:
        return {n: ((False, "no answer in 300 s" if isinstance(e, subprocess.TimeoutExpired) else "the process died"), None) for n in chosen(wanted)}
    out = {}
    for n in ours:
        try:
            other = size(n, LIBROSA[n](L, sf, Inputs(i)))[1] if n in LIBROSA else None
        except Exception as e:
            other = f"{type(e).__name__}: {e}"[:60]
        out[n] = (ours[n], other)
    return out


def main():
    args = sys.argv[1:]
    env = {**os.environ, "PYTHONPATH": args[1]} if args[:1] == ["--module"] else None
    wanted = args[2:] if env else args
    public = subprocess.run([PYTHON, "-c", NAMES], capture_output=True, text=True, check=True, env=env).stdout.split()
    missing = sorted(set(public) - {re.match(r"\w+", n)[0] for n in CALLS})
    paths = list(json.loads(TRACKS.read_text("utf-8"))["tracks"])

    with ProcessPoolExecutor(10) as pool:
        rows = list(pool.map(one, paths, [wanted] * len(paths), [env] * len(paths)))
    show = lambda v: "-" if v is None else f"{v:.6g}" if isinstance(v, float) else str(v)[:44]
    def middle(v):
        numbers = [x for x in v if isinstance(x, float)]
        return float(np.median(numbers)) if numbers else max(v, key=v.count) if all(x is not None for x in v) else None
    print(f"{len(public)} toolbox functions, {len(paths)} tracks\n\n{'function':32}{'works':10}{'Sonara':46}librosa")
    broken = 0
    for n in sorted(chosen(wanted), key=str.lower):
        works = sum(r[n][0][0] for r in rows); broken += works < len(rows)
        print(f"{n:32}{f'{works} of {len(rows)}':10}{show(middle([r[n][0][1] for r in rows])):46}{show(middle([r[n][1] for r in rows]))}")
        for p, r in zip(paths, rows) if wanted else ():
            print(f"    {Path(p).stem[:36]:38}{show(r[n][0][1]):46}{show(r[n][1])}")
    print(f"\n{len(chosen(wanted)) - broken} of {len(chosen(wanted))} calls work on every track" + (f"; without a line: {missing}" if missing else ""))
    sys.exit(bool(broken or missing))


if __name__ == "__main__":
    if sys.argv[1:] == ["child"]:
        child()
    elif not TRACKS.exists():
        sys.exit("needs the list of real tracks, scripts/tracks.json, which is not in git")
    elif importlib.util.find_spec("librosa") is None:  # librosa lives in its own environment
        sys.exit(subprocess.run([shutil.which("audio-python") or sys.exit("needs a Python with librosa"), "-X", "utf8", __file__, *sys.argv[1:]]).returncode)
    else:
        main()
