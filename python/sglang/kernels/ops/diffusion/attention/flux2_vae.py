# SPDX-License-Identifier: Apache-2.0
"""Full-context attention for the 512-wide FLUX.2 VAE bottleneck."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _scaled_softmax_bf16(
    logits, probabilities, columns: tl.constexpr, scale: tl.constexpr
):
    row = tl.program_id(0)
    offsets = tl.arange(0, columns)
    values = tl.load(logits + row * columns + offsets) * scale
    numerators = tl.exp(values - tl.max(values, axis=0))
    tl.store(
        probabilities + row * (2 * columns) + offsets,
        numerators / tl.sum(numerators, axis=0),
    )


def try_flux2_vae_attention(query, key, value):
    """Compute all 65536 keys per row for a single-image VAE decode."""
    query, key, value = query[0], key[0], value[0]
    rows = 768
    tokens, width = query.shape
    try:
        output = torch.empty_like(query)
        logits = torch.empty((rows, tokens), device=query.device, dtype=torch.float32)
    except torch.OutOfMemoryError:
        return None

    # Each CTA consumes one complete FP32 row before writing its BF16
    # probabilities to the first half of that row. Reuse 192 MiB for all tiles.
    probabilities = logits.view(torch.bfloat16)[:, :tokens]
    key_t = key.T
    scale = 1.0 / math.sqrt(width)
    for start in range(0, tokens, rows):
        count = min(rows, tokens - start)
        tile = slice(start, start + count)
        scores, probs = logits[:count], probabilities[:count]
        torch.mm(query[tile], key_t, out_dtype=torch.float32, out=scores)
        _scaled_softmax_bf16[(count,)](scores, probs, tokens, scale, num_warps=8)
        torch.mm(probs, value, out=output[tile])
    return output.unsqueeze(0)
