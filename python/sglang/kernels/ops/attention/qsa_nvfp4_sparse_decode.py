# SPDX-License-Identifier: Apache-2.0
"""Direct token-major NVFP4 QSA sparse paged decode/verify attention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 256
_TILE_TOKENS = 64
_MAX_SPLITS = 64


@cache_once
def _jit_qsa_nvfp4_sparse_decode_module() -> Module:
    return load_jit(
        "qsa_nvfp4_sparse_decode",
        cuda_files=["attention/qsa_nvfp4_sparse_decode.cuh"],
        cuda_wrappers=[("run", "sglang::qsa_nvfp4_sparse_decode::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


def choose_qsa_nvfp4_decode_splits(
    num_rows: int, num_kv_heads: int, topk: int, device: torch.device
) -> int:
    """Pick split-K count to keep SMs saturated without excess merge overhead."""
    if num_rows <= 0 or topk <= 0:
        return 1
    num_tiles = (topk + _TILE_TOKENS - 1) // _TILE_TOKENS
    if num_tiles <= 1:
        return 1
    props = torch.cuda.get_device_properties(device)
    num_sms = props.multi_processor_count
    base_ctas = num_rows * num_kv_heads
    # Each decode CTA uses 4 warps (~20 KB SMEM), so up to 6-8 CTAs/SM reside
    # concurrently to hide scattered NVFP4 HBM read latency.
    target_ctas = num_sms * 6
    if base_ctas >= target_ctas:
        return 1
    raw_splits = min(num_tiles, _MAX_SPLITS, (target_ctas + base_ctas - 1) // base_ctas)
    # Trim splits to the minimum count with the same ceil(num_tiles / splits) work.
    tiles_per_cta = (num_tiles + raw_splits - 1) // raw_splits
    splits = (num_tiles + tiles_per_cta - 1) // tiles_per_cta
    return max(1, min(splits, num_tiles, _MAX_SPLITS))


def can_use_qsa_nvfp4_sparse_decode(
    q: torch.Tensor,
    k_data: torch.Tensor,
    v_data: torch.Tensor,
    k_sf: torch.Tensor,
    v_sf: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    output_gate: Optional[torch.Tensor] = None,
) -> bool:
    if not (
        q.is_cuda
        and current_arch().is_sm_at_least(9, 0)
        and not torch.compiler.is_compiling()
        and q.ndim == 3
        and q.dtype == torch.bfloat16
        and q.shape[2] == _HEAD_DIM
        and q.stride(2) == 1
        and k_data.ndim == 3
        and v_data.ndim == 3
        and k_data.dtype == torch.uint8
        and v_data.dtype == torch.uint8
        and k_data.shape[2] == _HEAD_DIM // 2
        and v_data.shape == k_data.shape
        and k_sf.ndim == 3
        and v_sf.ndim == 3
        and k_sf.dtype == torch.uint8
        and v_sf.dtype == torch.uint8
        and k_sf.shape[2] == _HEAD_DIM // 16
        and v_sf.shape == k_sf.shape
        and k_data.shape[:2] == k_sf.shape[:2]
        and k_data.stride(2) == 1
        and v_data.stride(2) == 1
        and k_sf.stride(2) == 1
        and v_sf.stride(2) == 1
        and req_to_token.ndim == 2
        and req_to_token.dtype == torch.int32
        and req_to_token.stride(1) == 1
        and row_req.ndim == 1
        and row_req.dtype == torch.int32
        and row_req.is_contiguous()
        and indices.ndim == 2
        and indices.dtype == torch.int32
        and indices.stride(1) == 1
        and seq_lens.ndim == 1
        and seq_lens.dtype == torch.int32
        and seq_lens.is_contiguous()
    ):
        return False
    rows, num_qo_heads, _ = q.shape
    num_kv_heads = k_data.shape[1]
    if (
        rows <= 0
        or rows > 65535
        or num_kv_heads <= 0
        or num_qo_heads % num_kv_heads != 0
        or not (1 <= num_qo_heads // num_kv_heads <= 16)
        or row_req.shape[0] != rows
        or indices.shape[0] != rows
        or seq_lens.shape[0] != rows
        or indices.shape[1] <= 0
    ):
        return False
    if output_gate is not None:
        if not (
            output_gate.is_cuda
            and output_gate.dtype == torch.bfloat16
            and output_gate.ndim == 3
            and output_gate.shape == q.shape
            and output_gate.stride(2) == 1
            and output_gate.data_ptr() % 16 == 0
        ):
            return False
    return (
        k_data.data_ptr() % 16 == 0
        and v_data.data_ptr() % 16 == 0
        and k_sf.data_ptr() % 16 == 0
        and v_sf.data_ptr() % 16 == 0
    )


def qsa_nvfp4_sparse_decode(
    q: torch.Tensor,
    k_data: torch.Tensor,
    v_data: torch.Tensor,
    k_sf: torch.Tensor,
    v_sf: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    output_gate: Optional[torch.Tensor] = None,
    partial_out: Optional[torch.Tensor] = None,
    partial_lse: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    rows, num_qo_heads, _ = q.shape
    num_kv_heads = k_data.shape[1]
    topk = indices.shape[1]
    sp = (
        choose_qsa_nvfp4_decode_splits(rows, num_kv_heads, topk, q.device)
        if num_splits is None
        else int(num_splits)
    )
    out = torch.empty((rows, num_qo_heads, _HEAD_DIM), dtype=q.dtype, device=q.device)
    if sp > 1:
        if partial_out is None or partial_lse is None:
            partial_out = torch.empty(
                (sp, rows, num_qo_heads, _HEAD_DIM),
                dtype=torch.float32,
                device=q.device,
            )
            partial_lse = torch.empty(
                (sp, rows, num_qo_heads), dtype=torch.float32, device=q.device
            )
    else:
        if partial_out is None:
            partial_out = torch.empty(
                (1, 1, 1, 1), dtype=torch.float32, device=q.device
            )
        if partial_lse is None:
            partial_lse = torch.empty((1, 1, 1), dtype=torch.float32, device=q.device)
    gate_arg = output_gate if output_gate is not None else out
    _jit_qsa_nvfp4_sparse_decode_module().run(
        q,
        k_data,
        v_data,
        k_sf,
        v_sf,
        req_to_token,
        row_req,
        indices,
        seq_lens,
        gate_arg,
        output_gate is not None,
        out,
        partial_out,
        partial_lse,
        float(scale),
        int(sp),
    )
    return out
