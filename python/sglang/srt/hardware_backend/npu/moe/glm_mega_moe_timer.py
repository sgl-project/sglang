"""Bounded, one-prefill AscendTimer V2 capture for the 261205 E4M3 kernel."""
from pathlib import Path

import numpy as np
import torch

# AscendTimerV2.hpp: 8 fixed slots + 8 dynamic slots x 1024 experts.
CORES = 96
STRIDE = 16400
WORDS = CORES * (STRIDE + 16)
MAX_CALLS = 420
_capture = None


class TimerCapture:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.calls = []
        self.first_layer = None
        self.complete = False

    def reserve(self, layer, start, rows, device):
        if self.complete or len(self.calls) == MAX_CALLS:
            return None
        if self.first_layer is None:
            self.first_layer = layer
        elif layer == self.first_layer and start == 0:
            self.complete = True
            return None
        tensor = torch.zeros(WORDS, dtype=torch.int64, device=device)
        self.calls.append((layer, start, rows, tensor))
        return tensor

    def export(self, rank):
        folder = self.directory / f"rank{rank}"
        folder.mkdir(parents=True, exist_ok=True)
        for layer, start, rows, tensor in self.calls:
            data = tensor.cpu().numpy()
            pairs = data[:CORES * STRIDE].reshape(CORES, STRIDE // 2, 2)
            core, slot = np.nonzero(pairs[:, :, 1])
            np.savez_compressed(
                folder / f"layer{layer:02d}_row{start:04d}.npz",
                rows=rows, core=core.astype(np.uint8), slot=slot.astype(np.uint16),
                ticks=pairs[core, slot], counts=data[CORES * STRIDE:].reshape(CORES, 16)[:, :8],
            )


def begin_capture(directory):
    global _capture
    _capture = TimerCapture(directory)


def reserve_timer(layer, start, rows, device):
    if _capture is not None:
        return _capture.reserve(layer, start, rows, device)
    return None


def end_capture(rank):
    global _capture
    capture, _capture = _capture, None
    if capture is not None:
        capture.export(rank)
