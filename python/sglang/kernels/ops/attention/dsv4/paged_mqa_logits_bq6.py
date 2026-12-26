"""SM100/SM103 BLOCK_Q=6 (UMMA_N=192) MXFP4 paged MQA logits JIT kernel."""

from __future__ import annotations

from typing import Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.common import ceil_align

from .utils import make_name

_SPLIT_KV = 256
_PAGE_KV = 64
_NUM_HEADS = 32
_KEY_BYTES = 64


@cache_once
def is_sm100_fp4_paged_mqa_bq6_supported() -> bool:
    cuda = current_arch().cuda
    return cuda is not None and cuda.major == 10 and cuda.minor in (0, 3)


@cache_once
def _jit_sm100_fp4_paged_mqa_bq6_module():
    return load_jit(
        make_name("sm100_fp4_paged_mqa_logits_bq6"),
        cuda_files=["deepseek_v4/sm100_fp4_paged_mqa_logits_bq6.cuh"],
        cuda_wrappers=[
            ("metadata", "SM100Fp4PagedMqaBq6Kernel::metadata"),
            ("run", "SM100Fp4PagedMqaBq6Kernel::run"),
        ],
    )


def get_paged_mqa_logits_metadata_bq6(
    context_lens: torch.Tensor,
    num_sms: int,
    indices: torch.Tensor,
) -> torch.Tensor:
    lens_1d = context_lens.reshape(-1).to(torch.int32).contiguous()
    idx_1d = indices.reshape(-1).to(torch.int32).contiguous()
    schedule_meta = torch.empty(
        (num_sms + 1, 2), dtype=torch.int32, device=lens_1d.device
    )
    if lens_1d.numel() == 0:
        schedule_meta.zero_()
        return schedule_meta
    _jit_sm100_fp4_paged_mqa_bq6_module().metadata(
        lens_1d, idx_1d, schedule_meta, num_sms
    )
    return schedule_meta


def sm100_fp4_paged_mqa_logits_bq6(
    q_fp4_pair: Tuple[torch.Tensor, torch.Tensor],
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    indices: torch.Tensor,
) -> torch.Tensor:
    q_fp4, q_sf = q_fp4_pair
    if q_fp4.dim() == 4:
        assert q_fp4.shape[1] == 1, q_fp4.shape
        q_fp4 = q_fp4.squeeze(1)
    if q_sf.dim() == 3:
        assert q_sf.shape[1] == 1, q_sf.shape
        q_sf = q_sf.squeeze(1)
    num_q = q_fp4.shape[0]
    logits_stride = ceil_align(max(max_context_len, 1), _SPLIT_KV)
    logits_buf = torch.empty(
        (num_q, logits_stride), dtype=torch.bfloat16, device=q_fp4.device
    )
    logits = logits_buf[:, :max_context_len]
    if num_q == 0 or max_context_len == 0:
        return logits
    num_sms = schedule_meta.shape[0] - 1
    lens_1d = context_lens.reshape(-1).to(torch.int32).contiguous()
    idx_1d = indices.reshape(-1).to(torch.int32).contiguous()
    w_bf16 = (
        weights
        if weights.dtype == torch.bfloat16 and weights.is_contiguous()
        else weights.to(torch.bfloat16).contiguous()
    )
    _jit_sm100_fp4_paged_mqa_bq6_module().run(
        q_fp4,
        q_sf,
        k_cache,
        w_bf16,
        lens_1d,
        block_table,
        idx_1d,
        schedule_meta,
        logits,
        num_sms,
    )
    return logits
