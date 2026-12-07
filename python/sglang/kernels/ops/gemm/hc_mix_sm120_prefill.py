"""Qwen4 SM120 prefill for 8192 rows, four 2048-wide branches and rank 256."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# SM120 Qwen4 TP1 prefill. The four contiguous output tiles map to the
# same 64 hidden channels in the four residual branches.
@triton.jit
def _hc_mix_up(x, up, normalized, out):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    i = tl.arange(0, 256)
    col = (i // 64) * 2048 + tl.program_id(1) * 64 + i % 64
    acc = tl.zeros((64, 256), tl.float32)
    for k in range(0, 256, 32):
        pos = k + tl.arange(0, 32)
        a = tl.load(x + rows[:, None] * 256 + pos[None, :])
        w = tl.load(up + col[:, None] * 256 + pos[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    # Preserve the BF16 linear output and the original left-to-right sum.
    gates = tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32))
    r = tl.load(normalized + rows[:, None] * 8192 + col[None, :]).to(tl.float32)
    scaled = tl.permute(tl.reshape(gates * r, (64, 2, 2, 64)), (0, 3, 1, 2))
    even, odd = tl.split(scaled)
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    result = (((v0 + v1) + v2) + v3) * 0.25
    dst = tl.program_id(1) * 64 + tl.arange(0, 64)
    tl.store(out + rows[:, None] * 2048 + dst[None, :], result)


@torch.compile
def _hc_mix_down(x, down):
    return F.silu(F.linear(x, down) / 4)


def hc_mix_prefill(
    normalized: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> torch.Tensor:
    """Fuse the up projection, sigmoid and branch average without storing the gates."""
    # The Triton grid covers exactly these shapes and has no tail masks.
    assert normalized.shape == (8192, 8192)
    assert down.shape == (256, 8192) and up.shape == (8192, 256)
    assert all(t.is_contiguous() for t in (normalized, down, up))
    x = _hc_mix_down(normalized, down)
    out = x.new_empty((8192, 2048))
    _hc_mix_up[(8192 // 64, 2048 // 64)](
        x, up, normalized, out, num_warps=8, num_stages=3
    )
    return out
