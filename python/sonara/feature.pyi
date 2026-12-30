"""Type stubs for sonara.feature."""

from typing import Optional, Tuple

from numpy.typing import ArrayLike

from . import _AudioInput, _SpectrogramArray, _SpectrogramInput
from . import chroma_cens as chroma_cens, chroma_cqt as chroma_cqt, chroma_stft as chroma_stft
from . import chroma_vqt as chroma_vqt, delta as delta, fourier_tempogram as fourier_tempogram
from . import hybrid_tempogram as hybrid_tempogram, logfrequency_spectrogram as logfrequency_spectrogram
from . import melspectrogram as melspectrogram, mfcc as mfcc, pitch_spectrogram as pitch_spectrogram
from . import rms as rms, spectral_centroid as spectral_centroid, stack_memory as stack_memory
from . import tempogram as tempogram, tempogram_ratio as tempogram_ratio, tonnetz as tonnetz

# tempo and metrogram take the signal `y` or its onset envelope.
def tempo(*, y: Optional[_AudioInput] = None, onset_envelope: Optional[ArrayLike] = None, sr: int = 22050, hop_length: int = 512, start_bpm: float = 120.0, max_tempo: float = 320.0) -> float: ...
# metrogram: one row per meter, 2 to 7 beats per bar. Fewer than `win_length` onset values raise ValueError.
def metrogram(*, y: Optional[_AudioInput] = None, onset_envelope: Optional[ArrayLike] = None, sr: int = 22050, hop_length: int = 512, win_length: int = 384) -> _SpectrogramArray: ...
def detect_time_signature(metrogram: _SpectrogramInput) -> Tuple[str, float]: ...  # the strongest row as a label ("2/4") and its lead; not the meter of a track
