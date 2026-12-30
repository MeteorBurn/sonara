#!/usr/bin/env python3
"""A toolbox function answers a wrong argument with ValueError, and always comes back.

One line per wrong argument. The calls that used to run without an end or to end the process get a
process of their own with a time limit; all other calls run here, so a panic (`PanicException`, no subclass of `Exception`)
is caught as what it is. The signal and the spectrum are made up: these lines are about the arguments, not about the sound.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

import sonara

HERE = Path(__file__).resolve().parent
FLAC = str(HERE.parent / "fixtures" / "tagged.flac")
y = np.sin(np.arange(22050) * 0.1, dtype=np.float32)
D = sonara.stft(y)
P = np.abs(D) ** 2
F = sonara.fft_frequencies(sr=22050, n_fft=2048)
H = np.ones((12, 40), np.float32)
L, T = np.zeros((3, 5), np.float32), np.zeros((3, 3), np.float32)
CQ = sonara.cqt(y)
NONE = np.zeros((0, 0), np.complex64)
NO_FRAME = np.zeros((1025, 0), np.complex64)
nan, inf = float("nan"), float("inf")


def with_one(value):
    """The power spectrum with one entry replaced."""
    changed = P.copy()
    changed[5, 3] = value
    return changed


WRONG = [
    # files
    "sonara.load(FLAC, offset=-1.0)",
    "sonara.load(FLAC, offset=nan)",
    "sonara.load(FLAC, offset=inf)",
    "sonara.load(FLAC, duration=-1.0)",
    "sonara.load(FLAC, duration=nan)",
    # mel bands and weighting
    "sonara.mel(norm='x')",
    "sonara.perceptual_weighting(sonara.power_to_db(P), F[:500])",
    "sonara.perceptual_weighting(sonara.power_to_db(P), sonara.fft_frequencies(n_fft=4096))",
    # harmony
    "sonara.hpcp(sonara.power_to_db(P), F)",
    "sonara.hpcp(with_one(nan), F)",
    "sonara.hpcp(with_one(inf), F)",
    "sonara.hpcp(P, F[:100])",
    "sonara.dissonance(sonara.power_to_db(P), F)",
    "sonara.dissonance(with_one(nan), F)",
    "sonara.dissonance(P, F[:100])",
    "sonara.chords_from_frames(H[:6])",
    "sonara.chords_from_beats(H[:6], [0, 20])",
    # pitch
    "sonara.pyin(y, fmin=65.0, fmax=2000.0, sr=0)",
    "sonara.pyin(y, fmin=0.0, fmax=2000.0)",
    "sonara.pyin(y, fmin=nan, fmax=2000.0)",
    "sonara.pyin(y, fmin=1e-38, fmax=2000.0)",
    "sonara.pyin(y, fmin=2000.0, fmax=65.0)",
    "sonara.pyin(y, fmin=65.0, fmax=11026.0)",
    # spectra
    "sonara.phase_vocoder(D, rate=0.0)",
    "sonara.phase_vocoder(D, rate=-1.0)",
    "sonara.phase_vocoder(D, rate=nan)",
    "sonara.phase_vocoder(D, rate=inf)",
    "sonara.phase_vocoder(NONE, rate=1.0)",
    "sonara.phase_vocoder(NO_FRAME, rate=1.0)",
    "sonara.istft(NONE)",
    "sonara.istft(NO_FRAME)",
    "sonara.istft(D, hop_length=0)",
    # constant-Q
    "sonara.cqt(y, fmin=0.0)",
    "sonara.cqt(y, fmin=-5.0)",
    "sonara.cqt(y, fmin=nan)",
    "sonara.vqt(y, fmin=0.0)",
    "sonara.icqt(CQ, fmin=0.0)",
    "sonara.icqt(CQ, bins_per_octave=0)",
    "sonara.icqt(NONE)",
    "sonara.icqt(CQ, hop_length=0)",
    "sonara.icqt(CQ * nan)",
    "sonara.icqt(CQ[:, :0])",
    "sonara.cqt(y, sr=8000, n_bins=84)",
    "sonara.vqt(y, sr=8000, n_bins=84)",
    "sonara.vqt(y, gamma=-1.0)",
    "sonara.vqt(y, filter_scale=0.0)",
    "sonara.vqt(y, intervals=[])",
    "sonara.vqt(y, intervals=[1.0, 1.5, 2.0])",
    "sonara.vqt(y, intervals=[1.0, 1.5, 1.5])",
    "sonara.vqt(y, intervals=[1.0, nan, 1.5])",
    "sonara.vqt(y, intervals='unknown')",
    # pitch_to_chroma
    "sonara.pitch_to_chroma(0)",
    "sonara.pitch_to_chroma(252, bins_per_octave=0)",
    "sonara.pitch_to_chroma(252, n_chroma=0)",
    "sonara.pitch_to_chroma(252, bins_per_octave=36, n_chroma=10)",
    "sonara.pitch_to_chroma(252, fmin=0.0)",
    "sonara.pitch_to_chroma(252, fmin=nan)",
    "sonara.pitch_to_chroma(252, base='H')",
    "sonara.pitch_to_chroma(252, base=12)",
    # chroma_cqt / chroma_cens / chroma_vqt / tonnetz
    "sonara.chroma_cqt()",
    "sonara.chroma_cqt(C=np.zeros((0, 0), np.float32))",
    "sonara.chroma_cqt(C=-np.ones((24, 5), np.float32), bins_per_octave=12)",
    "sonara.chroma_cqt(C=np.full((24, 5), nan, np.float32), bins_per_octave=12)",
    "sonara.chroma_cqt(y=y, norm='l3')",
    "sonara.chroma_cqt(y=y, hop_length=0)",
    "sonara.chroma_cqt(y=y, n_octaves=0)",
    "sonara.chroma_cqt(y=y, bins_per_octave=0)",
    "sonara.chroma_cqt(y=y, fmin=0.0)",
    "sonara.chroma_cens()",
    "sonara.chroma_cens(y=y, n_chroma=24, bins_per_octave=24)",
    "sonara.chroma_cens(y=y, win_len_smooth=0)",
    "sonara.chroma_cens(y=y, win_len_smooth=40)",
    "sonara.chroma_cens(y=y, norm='bad')",
    "sonara.chroma_vqt(intervals='equal')",
    "sonara.chroma_vqt(y=y, intervals='bad')",
    "sonara.chroma_vqt(y=y, intervals=[1.0, 2.0])",
    "sonara.chroma_vqt(y=y, intervals='ji5', gamma=-1.0)",
    "sonara.tonnetz()",
    "sonara.tonnetz(chroma=np.zeros((0, 0), np.float32))",
    "sonara.tonnetz(chroma=np.ones((10, 4), np.float32))",
    "sonara.tonnetz(chroma=-np.ones((12, 4), np.float32))",
    "sonara.tonnetz(chroma=np.full((12, 4), nan, np.float32))",
    # checkerboard_kernel / diagonal_filter / diagonal_convolve / recurrence_novelty
    "sonara.checkerboard_kernel(0)",
    "sonara.checkerboard_kernel(9, var=0.0)",
    "sonara.checkerboard_kernel(9, var=-0.5)",
    "sonara.checkerboard_kernel(9, var=nan)",
    "sonara.diagonal_filter('hann', 0)",
    "sonara.diagonal_filter('hann', 2)",
    "sonara.diagonal_filter('hann', 9, slope=0.0)",
    "sonara.diagonal_filter('hann', 9, slope=-1.0)",
    "sonara.diagonal_filter('hann', 9, angle=nan)",
    "sonara.diagonal_convolve(np.zeros((0, 0), np.float32), np.ones((3, 3), np.float32))",
    "sonara.diagonal_convolve(np.ones((8, 8), np.float32), np.zeros((0, 0), np.float32))",
    "sonara.diagonal_convolve(np.ones((8, 8), np.float32), np.ones((3, 3), np.float32), mode='bad')",
    "sonara.diagonal_convolve(np.ones((8, 8), np.float32), np.ones((3, 3), np.float32), boundary='bad')",
    "sonara.recurrence_novelty(np.ones((8, 8), np.float32), kernel_size=0)",
    "sonara.recurrence_novelty(np.ones((8, 8), np.float32), var=-1.0)",
    # delta / stack_memory
    "sonara.delta(H, width=8)",
    "sonara.delta(H, width=1)",
    "sonara.delta(H, order=0)",
    "sonara.delta(H, width=9, order=2, polyorder=1)",
    "sonara.delta(H, width=9, order=1, polyorder=9)",
    "sonara.delta(H[:, :5], width=9, mode='interp')",
    "sonara.delta(H, mode='unknown')",
    "sonara.stack_memory(H, n_steps=0)",
    "sonara.stack_memory(H, delay=0)",
    "sonara.stack_memory(H, mode='unknown')",
    # agglomerative / subsegment / recurrence_matrix / cross_similarity / lag / path_enhance / shear
    "sonara.agglomerative(H, 0)",
    "sonara.agglomerative(H, 41)",
    "sonara.agglomerative(np.full((4, 10), nan, np.float32), 2)",
    "sonara.subsegment(H, [0, 20], n_segments=0)",
    "sonara.subsegment(H, [-1, 20], n_segments=2)",
    "sonara.recurrence_matrix(H, width=0)",
    "sonara.recurrence_matrix(H, width=40)",
    "sonara.recurrence_matrix(H, metric='manhattan')",
    "sonara.recurrence_matrix(H, mode='bad')",
    "sonara.recurrence_matrix(H, bandwidth='bad')",
    "sonara.recurrence_matrix(H, bandwidth=-1.0)",
    "sonara.recurrence_matrix(H, bandwidth=True)",
    "sonara.cross_similarity(H, H[:6])",
    "sonara.recurrence_to_lag(np.ones((4, 6), np.float32))",
    "sonara.lag_to_recurrence(np.ones((7, 4), np.float32))",
    "sonara.shear(H, axis=2)",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 2, window='hann')",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 9, n_filters=0)",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 9, max_ratio=0.0)",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 9, max_ratio=2.0, min_ratio=3.0)",
    # dtw / dtw_backtracking / path_to_steps / fill_off_diagonal / rqa / transition_*
    "sonara.fill_off_diagonal(np.ones((8, 8), np.float32), radius=-0.1)",
    "sonara.fill_off_diagonal(np.ones((8, 8), np.float32), radius=nan)",
    "sonara.dtw(np.zeros((0, 0), np.float32))",
    "sonara.dtw(np.full((4, 4), nan, np.float32))",
    "sonara.dtw(np.full((4, 4), -inf, np.float32))",
    "sonara.dtw(np.ones((4, 4), np.float32), subseq=True, global_constraints=True)",
    "sonara.dtw(np.ones((4, 4), np.float32), global_constraints=True, band_rad=-0.1)",
    "sonara.dtw(np.ones((4, 4), np.float32), step_sizes_sigma=[(0, 0)])",
    "sonara.dtw(np.ones((4, 4), np.float32), step_sizes_sigma=[(-1, 1)])",
    "sonara.dtw(np.ones((4, 4), np.float32), weights_add=[0.0])",
    "sonara.dtw(np.ones((4, 4), np.float32), weights_mul=[nan, 1.0, 1.0])",
    "sonara.path_to_steps([])",
    "sonara.path_to_steps([(-1, 0)])",
    "sonara.rqa(np.zeros((0, 0), np.float32))",
    "sonara.rqa(-np.ones((4, 4), np.float32))",
    "sonara.rqa(np.full((4, 4), nan, np.float32))",
    "sonara.rqa(np.ones((4, 4), np.float32), gap_onset=-1.0)",
    "sonara.rqa(np.ones((4, 4), np.float32), gap_extend=nan)",
    "sonara.transition_uniform(0)",
    "sonara.transition_loop(4, 1.5)",
    "sonara.transition_cycle(4, -0.1)",
    "sonara.transition_local(4, 0)",
    # rhythm, tempogram, plp, peak_pick, SuperFlux onset
    "sonara.feature.hybrid_tempogram()",
    "sonara.feature.hybrid_tempogram(y=y, sr=0)",
    "sonara.feature.hybrid_tempogram(y=y, hop_length=0)",
    "sonara.feature.hybrid_tempogram(y=y, win_length=0)",
    "sonara.feature.hybrid_tempogram(onset_envelope=np.ones(10, np.float32), win_length=384)",
    "sonara.feature.hybrid_tempogram(onset_envelope=np.append(np.ones(400, np.float32), np.float32(nan)))",
    "sonara.feature.tempogram(y=y, win_length=0)",
    "sonara.feature.fourier_tempogram(y=y, win_length=0)",
    "sonara.feature.tempogram_ratio(np.ones((1, 10), np.float32))",
    "sonara.plp(y, sr=0)",
    "sonara.plp(y, tempo_min=0.0)",
    "sonara.plp(y, tempo_min=200.0, tempo_max=100.0)",
    "sonara.onset_strength(y, sr=0)",
    "sonara.onset_strength(y, hop_length=0)",
    "sonara.onset_strength(y, lag=0)",
    "sonara.onset_strength(y, max_size=0)",
    "sonara.onset_strength_multi(y, max_size=0)",
    "sonara.onset_strength_multi(y, lag=0)",
    "sonara.peak_pick(np.ones(20, np.float32), method='unknown')",
    "sonara.peak_pick(np.ones(20, np.float32), delta=-0.1)",
    "sonara.peak_pick(np.ones(20, np.float32), delta=nan)",
    "sonara.peak_pick(np.array([0.0, nan, 1.0], np.float32), method='dp_value')",
    "sonara.peak_pick(np.array([0.0, inf, 1.0], np.float32), method='dp_count')",
    # libfmp filterbanks & spectrograms
    "sonara.frequency_filterbank([100.0, 50.0], [50.0, 100.0])",
    "sonara.frequency_filterbank([0.0, 100.0], [100.0, 100.0])",
    "sonara.frequency_filterbank([0.0, 100.0], [50.0])",
    "sonara.frequency_filterbank([0.0, 100.0], [50.0, 80.0], scale='invalid')",
    "sonara.frequency_filterbank([0.0, 100.0], [50.0, 80.0], window='invalid')",
    "sonara.logfrequency(sr=0.0)",
    "sonara.logfrequency(fmin=12000.0)",
    "sonara.logfrequency(bins_per_octave=0)",
    "sonara.pitch_filterbank(n_pitches=0)",
    "sonara.pitch_filterbank(intervals='unknown')",
    "sonara.feature.logfrequency_spectrogram()",
    "sonara.feature.logfrequency_spectrogram(S=-np.ones((1025, 4), np.float32))",
    "sonara.feature.logfrequency_spectrogram(S=np.ones((1025, 4), np.float32), tuning=None)",
    "sonara.feature.pitch_spectrogram()",
    "sonara.feature.pitch_spectrogram(y=y, hop_length=0)",
    "sonara.feature.pitch_spectrogram(S=np.ones((1025, 4), np.float32), tuning=None)",
    # pitch_basis, pitch_nmf, decompose_nmf, hpss, nn_filter, semitone_filterbank, iirt
    "sonara.pitch_basis(sr=0.0)",
    "sonara.pitch_basis(n_pitches=0)",
    "sonara.pitch_basis(offset=-1e-4)",
    "sonara.pitch_basis(harmonics=[1.0, 2.0], harmonic_weights=[1.0])",
    "sonara.pitch_nmf(-np.ones((1025, 4), np.float32))",
    "sonara.pitch_nmf(np.ones((1025, 4), np.float32), beta_loss='unknown')",
    "sonara.pitch_nmf(np.ones((1025, 4), np.float32), max_iter=0)",
    "sonara.decompose_nmf(np.ones((16, 8), np.float32), n_components=0)",
    "sonara.decompose_nmf(np.ones((16, 8), np.float32), n_iter=0)",
    "sonara.hpss(np.ones((16, 8), np.float32), kernel_size=0)",
    "sonara.hpss(np.ones((16, 8), np.float32), margin=0.5)",
    "sonara.nn_filter(np.ones((8, 10), np.float32), rec=np.eye(5, dtype=np.float32))",
    "sonara.nn_filter(np.ones((8, 10), np.float32), rec=-np.eye(10, dtype=np.float32))",
    "sonara.nn_filter(np.ones((8, 10), np.float32), aggregate='unknown')",
    "sonara.nn_filter(np.ones((8, 10), np.float32), metric='unknown')",
    "sonara.semitone_filterbank(n_bands=0)",
    "sonara.semitone_filterbank(fmin=11000.0, n_bands=1)",
    "sonara.iirt(y, sr=0)",
    "sonara.iirt(y, win_length=0)",
    "sonara.iirt(y, hop_length=0)",
    "sonara.iirt(np.zeros(500, np.float32), center=False)",
    # tiny frequencies, and initial probabilities of another length
    "sonara.pitch_basis(fmin=1e-30)",
    "sonara.pitch_nmf(np.ones((1025, 4), np.float32), fmin=1e-30)",
    "sonara.cqt(y, tuning=-1000)",
    "sonara.vqt(y, tuning=-1000)",
    "sonara.viterbi(L, T, log_init=np.zeros(2, np.float32))",
    "sonara.viterbi(L, T, log_init=np.zeros(5, np.float32))",
    "sonara.viterbi_discriminative(L, T, log_init=np.zeros(2, np.float32))",
    "sonara.viterbi_discriminative(L, T, log_init=np.zeros(5, np.float32))",
    "sonara.viterbi_binary(L, T)",
    # sizes that overflow
    "sonara.icqt(CQ, hop_length=2**62)",
    "sonara.icqt(CQ, fmin=1e-30)",
    "sonara.icqt(CQ, filter_scale=inf)",
    "sonara.icqt(CQ, bins_per_octave=2**40)",
    "sonara.checkerboard_kernel(2**62)",
    "sonara.diagonal_filter('hann', 2**62)",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 2**62)",
    "sonara.logfrequency(n_bins=2**62)",
    "sonara.logfrequency(n_fft=2**62)",
    "sonara.pitch_filterbank(n_pitches=2**62)",
    "sonara.pitch_filterbank(n_fft=2**62)",
    "sonara.decompose_nmf(np.ones((16, 8), np.float32), n_components=2**62)",
    "sonara.transition_uniform(2**40)",
    "sonara.transition_loop(2**40, 0.9)",
    "sonara.transition_cycle(2**40, 0.9)",
    "sonara.transition_local(2**40, 3)",
]
WRONG_WITHOUT_AN_END = [
    "sonara.cqt(y, bins_per_octave=0)",
    "sonara.vqt(y, bins_per_octave=0)",
    "sonara.pyin(y, fmin=65.0, fmax=1e38)",
    "sonara.pyin(y, fmin=1e-3, fmax=1e9)",
    "sonara.stream_with_resample(FLAC, block_length=0)",
    "sonara.stream_with_resample(FLAC, hop_length=0)",
    # sizes no memory holds
    "sonara.pitch_basis(tuning=-600)",
    "sonara.pitch_basis(fmin=1e-7)",
    "sonara.pitch_basis(fmin=1e-3)",
    "sonara.pitch_basis(n_fft=2, n_pitches=1, fmin=1.5e-6, n_residual=0)",
    "sonara.cqt(y, tuning=-300)",
    "sonara.cqt(np.zeros(22050 * 300, np.float32), hop_length=441, n_bins=12, tuning=-100)",
    "sonara.vqt(y, tuning=-300)",
    "sonara.cqt(y, fmin=1e-30)",
    "sonara.vqt(y, fmin=1e-30)",
    "sonara.cqt(y, filter_scale=1e9)",
    "sonara.vqt(y, filter_scale=1e9)",
    "sonara.cqt(y, n_bins=2**40)",
    "sonara.vqt(y, n_bins=2**40)",
    "sonara.cqt(y, hop_length=2**40)",
    "sonara.vqt(y, hop_length=2**40)",
    "sonara.chroma_cqt(y=y, n_octaves=2**40)",
    "sonara.chroma_cens(y=y, n_octaves=2**40)",
    "sonara.chroma_vqt(y=y, intervals='ji5', bins_per_octave=2**40)",
    "sonara.chroma_vqt(y=y, intervals='ji5', bins_per_octave=2**20)",
    "sonara.chroma_vqt(V=np.abs(CQ), intervals='ji5', bins_per_octave=2**40)",
    "sonara.chroma_cens(C=np.abs(CQ), bins_per_octave=12, win_len_smooth=2**40 + 1)",
    "sonara.chroma_cens(C=np.abs(CQ), bins_per_octave=12, win_len_smooth=2**62 + 1)",
    "sonara.pitch_to_chroma(2**40)",
    "sonara.pitch_to_chroma(2**62)",
    "sonara.plp(np.ones(22050, np.float32), hop_length=1, tempo_max=1e9)",
    "sonara.iirt(y, win_length=10**12)",
    "sonara.iirt(y, win_length=2**62)",
    "sonara.semitone_filterbank(n_bands=2**60)",
    "sonara.icqt(CQ, hop_length=2**40)",
    "sonara.icqt(CQ, fmin=1e-7)",
    "sonara.icqt(CQ, filter_scale=1e9)",
    "sonara.icqt(CQ, bins_per_octave=2**20)",
    "sonara.checkerboard_kernel(2**20)",
    "sonara.recurrence_novelty(np.ones((8, 8), np.float32), kernel_size=2**40)",
    "sonara.diagonal_filter('hann', 2**20)",
    "sonara.diagonal_filter('hann', 2**20, slope=2.0)",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 2**20)",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 9, n_filters=2**40)",
    "sonara.path_enhance(np.ones((8, 8), np.float32), 9, n_filters=2**62)",
    "sonara.logfrequency(n_bins=2**40)",
    "sonara.logfrequency(n_fft=2**40)",
    "sonara.logfrequency(bins_per_octave=2**20)",
    "sonara.logfrequency(bins_per_octave=2**40)",
    "sonara.pitch_filterbank(n_pitches=2**40)",
    "sonara.pitch_filterbank(n_fft=2**40)",
    "sonara.decompose_nmf(np.ones((16, 8), np.float32), n_components=2**22)",
    "sonara.decompose_nmf(np.ones((16, 8), np.float32), n_components=2**40)",
    "sonara.transition_uniform(2**20)",
    "sonara.transition_loop(2**20, 0.9)",
    "sonara.transition_cycle(2**20, 0.9)",
    "sonara.transition_local(2**20, 3)",
]
# These have an answer, and used not to give it.
RIGHT = {
    "sonara.mel(norm='none').max() > 0.9 > sonara.mel().max()": False,
    "np.isfinite(sonara.phase_vocoder(D, rate=1e30)).all()": False,
    "np.array_equal(sonara.hpcp(P[::2], F[::2]), sonara.hpcp(P[::2].copy(), F[::2].copy()))": False,
    "sonara.dissonance(P[::2], F[::2]) == sonara.dissonance(P[::2].copy(), F[::2].copy())": False,
    "sonara.load(FLAC, offset=0.1, duration=inf)[0].shape == sonara.load(FLAC, offset=0.1)[0].shape": False,
    "sonara.load(FLAC, offset=0.1, duration=1e30)[0].shape == sonara.load(FLAC, offset=0.1)[0].shape": False,
    "sonara.interval_to_fjs(inf) == sonara.interval_to_fjs(-1.0) == ''": True,
    "sonara.hz_to_fjs(inf) == sonara.hz_to_fjs(1e-38, ref_freq=1e38) == ''": True,
    "np.all(np.diff(sonara.pythagorean_intervals(bins_per_octave=440)) >= 0)": True,
    "len(sonara.pythagorean_intervals(bins_per_octave=440)) == 440": True,
    "int(np.argmax(sonara.pitch_to_chroma(252, fmin=55.0)[:, 0])) == 9": False,
    "int(np.argmax(sonara.pitch_to_chroma(252, fmin=55.0, base='A')[:, 0])) == 0": False,
    "list(np.argmax(sonara.pitch_to_chroma(6, bins_per_octave=36, fmin=32.70319566257483 * 2**(1/36)), axis=0)) == [0, 1, 1, 1, 2, 2]": False,
    "np.array_equal(sonara.chroma_vqt(y=y, intervals='equal', bins_per_octave=12, gamma=0.0, fmin=55.0), sonara.chroma_cqt(y=y, bins_per_octave=12, n_chroma=12, fmin=55.0))": False,
    "np.allclose(sonara.tonnetz(chroma=np.eye(12, dtype=np.float32)[:, [9]]), [[1.0], [0.0], [-1.0], [0.0], [0.0], [0.5]], atol=1e-6)": False,
    "all(callable(getattr(sonara.feature, n)) and callable(getattr(sonara, n)) for n in ('chroma_cqt', 'chroma_cens', 'chroma_vqt', 'tonnetz'))": False,
    "all(callable(getattr(sonara.feature, n)) and callable(getattr(sonara, n)) for n in ('delta', 'stack_memory'))": False,
    "all(callable(getattr(sonara.util, n)) and callable(getattr(sonara, n)) for n in ('shear', 'fill_off_diagonal'))": False,
    "np.allclose(sonara.delta(np.arange(20, dtype=np.float32)[None, :] * 3.0 + 7.0), 3.0, atol=1e-5)": False,
    "list(sonara.agglomerative(np.ones((3, 10), np.float32), 4)) == [0, 4, 6, 8]": False,
    "list(sonara.subsegment(np.ones((3, 10), np.float32), [0, 1, 10], n_segments=2))[:2] == [0, 1]": False,
    "np.isclose(sonara.rqa(np.eye(20, dtype=np.float32) - np.diag(np.arange(20) == 10), gap_onset=5.0, gap_extend=0.5)[0][-1, -1], 14.0)": False,
    "np.isfinite(sonara.rqa(np.eye(6, dtype=np.float32), gap_onset=1.0, gap_extend=inf)[0]).all()": False,
    "sonara.fill_off_diagonal(np.ones((10, 10), np.float32), radius=0.05, value=0.0)[0, 0] == 1.0": False,
    "all(callable(getattr(sonara.feature, n)) and callable(getattr(sonara, n)) for n in ('tempogram', 'fourier_tempogram', 'hybrid_tempogram', 'tempogram_ratio'))": False,
    "callable(sonara.util.peak_pick) and callable(sonara.peak_pick)": False,
    "list(sonara.peak_pick(np.array([0]*10 + [0.3, 0, 1.0] + [0]*7, np.float32), pre_max=1, post_max=1, pre_avg=1, post_avg=1, delta=0.1, wait=5, method='dp_value')) == [12]": False,
    "list(sonara.peak_pick(np.array([0]*10 + [0.3, 0, 1.0] + [0]*7, np.float32), pre_max=1, post_max=0, pre_avg=1, post_avg=0, delta=0.1, wait=5, method='dp_value')) == [12]": False,
    "all(callable(getattr(sonara.feature, n)) and callable(getattr(sonara, n)) for n in ('logfrequency_spectrogram', 'pitch_spectrogram'))": False,
    "sonara.logfrequency(bins_per_octave=24).shape == (202, 1025)": False,
    "sonara.pitch_filterbank().shape == (128, 1025)": False,
    "all(callable(getattr(sonara.decompose, n)) and callable(getattr(sonara, n)) for n in ('hpss', 'decompose_nmf', 'pitch_nmf', 'nn_filter'))": False,
    "callable(sonara.core.iirt) and callable(sonara.iirt)": False,
    "sonara.pitch_basis().shape == (1025, 89)": False,
    "sonara.pitch_basis(n_fft=256).shape == (129, 89)": False,
    "np.array_equal(sonara.hpss(P[:40, :20], kernel_size=10**9), sonara.hpss(P[:40, :20], kernel_size=81))": True,
    "np.array_equal(sonara.hpss(P[:40, :20], kernel_size=2**64 - 1), sonara.hpss(P[:40, :20], kernel_size=81))": True,
    "len(sonara.semitone_filterbank()[0]) == 85 and len(sonara.semitone_filterbank(tuning=0.5)[0][69]) == 5": False,
    "sonara.pitch_nmf(np.zeros((1025, 6), np.float32), beta_loss='itakura-saito', fit=True, max_iter=5)[1].sum() == 0.0": False,
}

passed = 0
errors = []


def run(call, alone, check):
    """`check(outcome)` of a call: its value, or the exception it ended with."""
    global passed
    if alone:
        code = f"from test_toolbox_arguments import *; {check.__name__}(outcome({call!r}))"
        try:
            done = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=5)
            problem = done.returncode and (done.stderr.strip().splitlines() or ["the process died"])[-1]
        except subprocess.TimeoutExpired:
            problem = "no answer within 5 s"
    else:
        try:
            problem = check(outcome(call))
        except AssertionError as e:
            problem = str(e)
    if problem:
        errors.append(call)
        print(f"  FAIL  {call}: {problem}")
    else:
        passed += 1
        print(f"  PASS  {call}")


def outcome(call):
    try:
        return eval(call, globals())
    except BaseException as e:  # a panic is no Exception
        return e


def is_value_error(result):
    assert isinstance(result, ValueError), f"{type(result).__name__}: {str(result)[:80]!r}"


def is_true(result):
    assert not isinstance(result, BaseException) and bool(result), repr(result)[:100]


if __name__ == "__main__":
    for line in WRONG:
        run(line, False, is_value_error)
    for line in WRONG_WITHOUT_AN_END:
        run(line, True, is_value_error)
    for line, alone in RIGHT.items():
        run(line, alone, is_true)
    print("=" * 70)
    print(f"  RESULTS: {passed} PASSED, {len(errors)} FAILED out of {passed + len(errors)} tests")
    print("=" * 70)
    sys.exit(bool(errors))