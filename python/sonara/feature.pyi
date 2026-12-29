"""Type stubs for sonara.feature."""

from typing import Optional, Tuple

from numpy.typing import ArrayLike

from . import _AudioInput, _SpectrogramArray, _SpectrogramInput
from . import chroma_stft as chroma_stft, melspectrogram as melspectrogram, mfcc as mfcc
from . import rms as rms, spectral_centroid as spectral_centroid

# tempo and metrogram take the signal `y` or its onset envelope.
def tempo(*, y: Optional[_AudioInput] = None, onset_envelope: Optional[ArrayLike] = None, sr: int = 22050, hop_length: int = 512, start_bpm: float = 120.0, max_tempo: float = 320.0) -> float: ...
# metrogram: one row per meter, 2 to 7 beats per bar. Fewer than `win_length` onset values raise ValueError.
def metrogram(*, y: Optional[_AudioInput] = None, onset_envelope: Optional[ArrayLike] = None, sr: int = 22050, hop_length: int = 512, win_length: int = 384) -> _SpectrogramArray: ...
def detect_time_signature(metrogram: _SpectrogramInput) -> Tuple[str, float]: ...  # the strongest row as a label ("2/4") and its lead; not the meter of a track
