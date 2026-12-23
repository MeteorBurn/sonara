"""Write sonara/models/madmom/*.bin from the .npz files of the madmom downbeat networks.

    python scripts/convert_beat_model.py <rekordbox-beatgrid-reconstruction>/models

Everything is little-endian float32 without a header; `rekordbox/high_precision/network.rs`
reads it and holds the shapes. A network file is its 38 arrays in the order of the .npz: three
layers of a forward and a backward LSTM cell (kernel, recurrent kernel, bias, the peepholes of
the input, forget and output gates), then the dense kernel and bias. `filterbanks.bin` holds,
band after band, the first bin and the number of weights as uint32, then the weights.
"""

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "sonara" / "models" / "madmom"


def main(source):
    for fold in (7, 8):
        arrays = np.load(source / f"model{fold}_weights.npz", allow_pickle=False)
        data = b"".join(arrays[name].astype("<f4").tobytes() for name in arrays.files)
        (OUT / f"downbeats_blstm_{fold}.bin").write_bytes(data)
    banks = np.load(source / "filterbanks.npz", allow_pickle=False)
    with (OUT / "filterbanks.bin").open("wb") as out:
        for name in ("fb1024", "fb2048", "fb4096"):
            for band in banks[name].astype("<f4").T:
                bins = np.flatnonzero(band)
                first, end = bins[0], bins[-1] + 1
                out.write(np.array([first, end - first], "<u4").tobytes() + band[first:end].tobytes())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
