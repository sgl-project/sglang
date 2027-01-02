"""Reproducible packed GGUF matrices without a model download."""

import numpy as np
from gguf import GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as Q


def packed_weight(q: Q, n: int, k: int, seed: int) -> np.ndarray:
    """Randomize codes and per-block scales while keeping all FP16 headers finite."""
    block, size = GGML_QUANT_SIZES[q]
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, (n, k // block, size), dtype=np.uint8)
    offset = size - 2 if q in (Q.Q3_K, Q.Q6_K) else 0
    fields = 2 if q in (Q.Q4_K, Q.Q5_K) else 1
    scales = rng.uniform(0.0005, 0.0015, (*data.shape[:2], fields))
    if fields == 2:
        scales[..., 1] *= 8 if q == Q.Q4_K else 16
    data[..., offset : offset + 2 * fields] = scales.astype("<f2").view(np.uint8)
    return data.reshape(n, -1)
