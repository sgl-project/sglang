"""Shared-K preshuffled FP8 paged MQA logits for gfx950 target-verify batches.

See ``csrc/dsa/dcp_verify_paged_mqa_logits_hip.cuh``: processes all ``next_n``
verify rows of each request together in one CTA (``next_n / 2`` waves, 2 rows
per wave, <= 122 VGPRs, 0 spills), streaming each 8 KiB preshuffled index-K
page once into LDS instead of ``next_n`` redundant times.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_HEADS = 32
HEAD_DIM = 128
PAGE_SIZE = 64
PAGE_BYTES = PAGE_SIZE * (HEAD_DIM + 4)  # 8448 B
SUPPORTED_NEXT_N = (4, 6, 8)
MAX_BATCH_SIZE = 128

_CFLAGS = [
    "-O3",
    "-ffp-contract=off",
    "-fno-honor-nans",
    "-mllvm",
    "-amdgpu-mfma-vgpr-form",
    "-mllvm",
    "-amdgpu-early-inline-all=true",
    "-mllvm",
    "-amdgpu-function-calls=false",
]


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "dcp_verify_paged_mqa_logits_hip",
        cuda_files=["dsa/dcp_verify_paged_mqa_logits_hip.cuh"],
        cuda_wrappers=[
            ("build_schedule", "DcpVerifyPagedMqaHipKernel::build_schedule"),
            ("run_4", "DcpVerifyPagedMqaHipKernel::run<4>"),
            ("run_6", "DcpVerifyPagedMqaHipKernel::run<6>"),
            ("run_8", "DcpVerifyPagedMqaHipKernel::run<8>"),
        ],
        extra_cuda_cflags=_CFLAGS,
    )


def warm_dcp_verify_paged_mqa_logits() -> None:
    """Pre-load the JIT module before CUDA graph capture."""
    _jit_module()


def default_num_ctas(batch_size: int, next_n: int = 6) -> int:
    """Grid size tuned on MI355X (256 CUs): 5 CTAs/CU (1280) for L=6, 512/768 for L=8."""
    if next_n == 6:
        return 1280 if batch_size in (8, 32, 64) or batch_size > 48 else 1024
    if batch_size <= 8:
        return 512
    return 768


def build_dcp_verify_mqa_schedule(
    row_lens: torch.Tensor,
    B: int,
    next_n: int,
    max_seq_len: int,
    num_ctas: Optional[int] = None,
) -> torch.Tensor:
    """Build CUDA-graph-capturable ``[num_ctas, 4]`` int32 page schedule once per forward."""
    if num_ctas is None:
        num_ctas = default_num_ctas(B, next_n)
    sched = torch.empty((num_ctas, 4), dtype=torch.int32, device=row_lens.device)
    _jit_module().build_schedule(
        row_lens.contiguous(), sched, int(B), int(next_n), int(max_seq_len)
    )
    return sched


def dcp_verify_paged_mqa_logits_hip(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    row_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_seq_len: int,
    *,
    B: int,
    next_n: int,
    schedule: Optional[torch.Tensor] = None,
    num_ctas: Optional[int] = None,
    out_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Shared-K target-verify paged MQA logits on gfx950 (preshuffled page_size=64)."""
    rows = B * next_n
    if out_logits is None:
        out_logits = torch.empty(
            (rows, max_seq_len), dtype=torch.float32, device=q_fp8.device
        )
    if rows == 0:
        return out_logits
    rl = row_lens.contiguous()
    if schedule is None:
        schedule = build_dcp_verify_mqa_schedule(
            rl, B, next_n, max_seq_len, num_ctas=num_ctas
        )
    q_u8 = q_fp8[:rows].contiguous().view(torch.uint8)
    kv_u8 = kv_cache_fp8.view(torch.uint8).view(kv_cache_fp8.shape[0], PAGE_BYTES)
    w = weights[:rows].contiguous()
    bt = block_tables[:rows]
    if bt.dtype != torch.int32 or bt.stride(1) != 1:
        bt = bt.to(torch.int32).contiguous()
    mod = _jit_module()
    if next_n == 6:
        mod.run_6(q_u8, kv_u8, w, rl, bt, schedule, out_logits)
    elif next_n == 8:
        mod.run_8(q_u8, kv_u8, w, rl, bt, schedule, out_logits)
    elif next_n == 4:
        mod.run_4(q_u8, kv_u8, w, rl, bt, schedule, out_logits)
    else:
        raise ValueError(f"Unsupported next_n={next_n}, expected one of {SUPPORTED_NEXT_N}")
    return out_logits
