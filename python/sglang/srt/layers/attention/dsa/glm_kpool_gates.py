"""Six-token GLM-5.3-Flash NoPE indexer projections on SM103."""

import torch
import triton
import triton.language as tl


@triton.jit
def _glm_kpool_gates(X, WK, WG, WH, Key, Gate, Head):
    # Blocks reuse each row of weights across a small group of tokens.
    # All 4096 columns are accumulated inside the CTA without an atomic merge.
    channel = tl.program_id(0)
    rows = tl.program_id(1) * 2 + tl.arange(0, 2)
    cols = tl.arange(0, 4096)
    x = tl.load(X + rows[:, None] * 4096 + cols[None, :])
    if channel < 256:
        weight = tl.where(channel < 128, WK, WG)
        w = tl.load(weight + (channel % 128) * 4096 + cols).to(tl.float32)
    else:
        w = tl.load(WH + (channel - 256) * 4096 + cols)
    sums = tl.sum(x.to(tl.float32) * w[None, :], axis=1)
    if channel < 256:
        out = tl.where(channel < 128, Key, Gate)
        tl.store(out + rows * 128 + (channel % 128), sums.to(tl.bfloat16))
    else:
        # Retain the FP32 output and initial 1/sqrt(num_index_heads) factor.
        # The downstream Q and softmax scales remain separate.
        tl.store(Head + rows * 32 + channel - 256, sums * 0.1767766952966369)


def supports_kpool_gates(x, wk, wg, wh):
    return (
        x.is_cuda
        and x.device == wk.device == wg.device == wh.device
        and x.dtype == wk.dtype == wg.dtype == torch.bfloat16
        and wh.dtype == torch.float32
        and x.shape == (6, 4096)
        and wk.shape == wg.shape == (128, 4096)
        and wh.shape == (32, 4096)
        and x.is_contiguous()
        and wk.is_contiguous()
        and wg.is_contiguous()
        and wh.is_contiguous()
        and torch.cuda.get_device_capability(x.device) == (10, 3)
    )


def kpool_gates(x, wk, wg, wh):
    """Fused projection on shapes admitted by supports_kpool_gates."""
    key = x.new_empty((6, 128))
    gate = x.new_empty((6, 128))
    head = x.new_empty((6, 32), dtype=torch.float32)
    _glm_kpool_gates[(288, 3)](x, wk, wg, wh, key, gate, head, num_warps=8)
    return key, gate, head
