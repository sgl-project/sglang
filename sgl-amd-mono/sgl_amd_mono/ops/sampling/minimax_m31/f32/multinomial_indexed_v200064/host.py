# SPDX-License-Identifier: Apache-2.0
"""Host wrapper for 1-launch FlyDSL indexed multinomial sampler (V=200064, FP32)."""

import torch

from sgl_amd_mono.ops.common.tensor_shim import _run_compiled

from .kernel import VOCAB, compile_multinomial_indexed_1wg


def multinomial_indexed(
    probs: torch.Tensor,      # [B, stride, 200064] fp32 contiguous
    row_idx: torch.Tensor,    # [B] int32 or int64 contiguous
    seed: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample one token per batch row from probs[b, row_idx[b], :] in 1 FlyDSL launch."""
    assert probs.ndim == 3 and probs.shape[2] == VOCAB
    assert probs.dtype == torch.float32 and probs.is_contiguous()
    bs, stride, _ = probs.shape
    assert row_idx.ndim == 1 and row_idx.shape[0] == bs and row_idx.is_contiguous()
    assert row_idx.dtype in (torch.int32, torch.int64)
    if out is None:
        out = torch.empty((bs,), dtype=torch.int64, device=probs.device)
    else:
        assert out.shape == (bs,) and out.dtype == torch.int64 and out.is_contiguous()
    if bs == 0:
        return out
    seed_i32 = int(seed) & 0x7FFFFFFF
    _run_compiled(
        compile_multinomial_indexed_1wg(),
        probs.data_ptr(),
        row_idx.data_ptr(),
        out.data_ptr(),
        int(stride),
        int(row_idx.element_size()),
        seed_i32,
        int(bs),
        torch.cuda.current_stream(),
    )
    return out


def warmup_multinomial_indexed(device: torch.device | None = None) -> None:
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    p = torch.zeros((1, 1, VOCAB), dtype=torch.float32, device=device)
    p[0, 0, 0] = 1.0
    r = torch.zeros((1,), dtype=torch.int32, device=device)
    multinomial_indexed(p, r, 1)
