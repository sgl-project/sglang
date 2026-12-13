"""DCP sliding-window MLA on gfx950 (csrc/attention/dcp_window_mla_gfx950.cuh): each
query row attends to its rank-local window keys, given as indices into a raw FP8 E4M3
[N, 576] KV cache, for 1..16 heads. Same contract as ``triton_sparse_mla_fwd`` with
``bf16_dot=True`` and ``return_lse=True``, but the LSE comes back in base 2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

D_V, D_ROPE, ROW_BYTES, MAX_HEADS = 512, 64, 576, 16
# One block per query row and no key split: measured from 72 rows up; smaller
# batches keep the Triton kernel, which splits the keys.
MIN_ROWS = 48


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "dcp_window_mla_gfx950",
        cuda_files=["attention/dcp_window_mla_gfx950.cuh"],
        cuda_wrappers=[("run", "DcpWindowMlaGfx950Kernel::run")],
    )


def _strides_ok(x: torch.Tensor) -> bool:
    # 16-byte bf16x8 loads of every (row, head)
    return x.stride(2) == 1 and x.stride(0) % 8 == 0 and x.stride(1) % 8 == 0


def supports_dcp_window_mla_gfx950(
    q_nope: torch.Tensor, q_rope: torch.Tensor, kv: torch.Tensor
) -> bool:
    """Whether dcp_window_mla_gfx950 takes these operands (gfx950 is the caller's)."""
    return (
        q_nope.dtype == q_rope.dtype == torch.bfloat16
        and kv.dtype == torch.float8_e4m3fn
        and q_nope.dim() == q_rope.dim() == 3
        and q_nope.shape[0] >= MIN_ROWS
        and 1 <= q_nope.shape[1] <= MAX_HEADS
        and q_nope.shape[2] == D_V
        and q_rope.shape == (q_nope.shape[0], q_nope.shape[1], D_ROPE)
        and _strides_ok(q_nope)
        and _strides_ok(q_rope)
        and kv.shape[-1] == ROW_BYTES
        and kv.stride(0) == ROW_BYTES
        and kv.stride(-1) == 1
    )


def dcp_window_mla_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(out [T, H, 512] bf16, base-2 lse [T, H] fp32) of each row's attention over the
    keys ``kv[indices[t]]`` (-1: masked); lse is -inf for a row with no key."""
    rows, heads, _ = q_nope.shape
    idx = indices.reshape(rows, -1)
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    out = torch.empty((rows, heads, D_V), device=q_nope.device, dtype=torch.bfloat16)
    lse = torch.empty((rows, heads), device=q_nope.device, dtype=torch.float32)
    _jit_module().run(
        q_nope,
        q_rope,
        kv.view(torch.uint8).reshape(kv.shape[0], ROW_BYTES),
        idx.contiguous(),
        out,
        lse,
        float(sm_scale),
    )
    return out, lse
