# SPDX-License-Identifier: Apache-2.0
"""Use the live CUDA erf GELU mapping for every BF16 encoding."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_TABLES: dict[torch.device, torch.Tensor] = {}
_BLOCK = 2048
_MIN_ELEMENTS = 4096 * 8192  # One 1024² Anima image at the FFN hidden width.


def _table(device: torch.device) -> torch.Tensor | None:
    result = _TABLES.get(device)
    if result is not None:
        return result
    # A graph keeps the allocation's address. Only initialize outside capture
    # and publish a complete, immutable 128 KiB table for the device lifetime.
    if torch.cuda.is_current_stream_capturing():
        return None
    bits = torch.arange(65536, device=device, dtype=torch.int32).short()
    result = F.gelu(bits.view(torch.bfloat16))
    torch.cuda.current_stream(device).synchronize()
    return _TABLES.setdefault(device, result)


@triton.jit
def _gelu_erf_lookup_kernel(x, table, out, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    codes = tl.load(x + offsets).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(out + offsets, tl.load(table + codes))


@replay_launches
def _lookup(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    _gelu_erf_lookup_kernel[(x.numel() // _BLOCK,)](x, table, out, _BLOCK, num_warps=4)
    return out


def try_gelu_erf_lookup(x: torch.Tensor) -> torch.Tensor | None:
    """Return None for pre-SM100, short, non-dense or incomplete-tile inputs."""
    if (
        torch.compiler.is_compiling()
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not current_arch().is_sm_at_least(10)
        or x.numel() < _MIN_ELEMENTS
        or x.numel() % _BLOCK
        or not x.is_contiguous()
        or x.is_neg()
    ):
        return None
    with torch.cuda.device(x.device):
        table = _table(x.device)
        if table is None:
            return None
        return _lookup(x, table)
