"""Ascend collectives and LSE merge for MLA decode context parallelism."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention.npu_dcp import (
    can_sfa_dcp_exchange,
    combine_npu_dcp_lse,
    is_triton_ascend_available,
    merge_sfa_dcp_exchange,
    pack_npu_dcp_output_lse,
    pack_sfa_dcp_exchange,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.layers.dcp.comm import (
    cp_lse_ag_out_rs_mla_npu,
    dcp_a2a_lse_reduce,
)
from sglang.srt.runtime_context import get_parallel


def get_mla_dcp_backend(backend):
    """Find the full-attention backend behind TBO and hybrid dispatchers."""
    return getattr(backend, "full_attn_backend", backend)


def _use_npu_dcp_triton_a2a() -> bool:
    return envs.SGLANG_ENABLE_NPU_DCP_TRITON_A2A.get() and is_triton_ascend_available()


def dcp_a2a_reduce_npu_triton(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    *,
    softmax_sum: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pack partials and FP32 LSE, run one HCCL all-to-all, and merge locally.

    Uses the bit-preserving INT32 exchange fast path for BF16 power-of-two
    shapes and falls back to the 4-lane BF16/FP16 or FP32 Triton path otherwise.
    When ``softmax_sum`` is provided, ``cp_attn_lse`` is treated as
    ``softmax_max`` and ``softmax_max + log(softmax_sum)`` is fused into pack.
    """
    world_size = cp_group.world_size
    if world_size == 1:
        return cp_attn_out

    if cp_attn_lse.ndim == 2:
        cp_attn_lse = cp_attn_lse.unsqueeze(-1)
    if cp_attn_lse.dtype != torch.float32:
        cp_attn_lse = cp_attn_lse.float()
    if softmax_sum is not None:
        if softmax_sum.ndim == 2:
            softmax_sum = softmax_sum.unsqueeze(-1)
        if softmax_sum.dtype != torch.float32:
            softmax_sum = softmax_sum.float()

    tokens, total_heads, head_dim = cp_attn_out.shape
    if can_sfa_dcp_exchange(cp_attn_out, cp_attn_lse, world_size):
        send, token_dim = pack_sfa_dcp_exchange(
            cp_attn_out, cp_attn_lse, world_size, softmax_sum=softmax_sum
        )
        recv = torch.empty_like(send)
        cp_group.all_to_all_single(recv, send)
        return merge_sfa_dcp_exchange(
            recv,
            tokens=tokens,
            local_heads=total_heads // world_size,
            head_dim=head_dim,
            token_dim=token_dim,
            out_dtype=cp_attn_out.dtype,
        )

    send = pack_npu_dcp_output_lse(
        cp_attn_out, cp_attn_lse, world_size, softmax_sum=softmax_sum
    )
    recv = torch.empty_like(send)
    cp_group.all_to_all_single(recv, send)
    return combine_npu_dcp_lse(recv, head_dim)


def forward_mla_attention_npu(
    module,
    backend,
    forward_batch,
    q_nope_out,
    k_nope,
    q_pe,
    k_pe,
    **attn_kwargs,
):
    """Run local attention, merge DCP partials, and restore this TP rank's heads.

    Device-specific arguments stay with the caller. DSA uses the fused Ascend
    Triton A2A merge when enabled and falls back to ``cp_lse_ag_out_rs_mla_npu``;
    dense MLA retains the compact Triton A2A merge.
    """
    use_dcp = backend.uses_dcp_partial_attention(forward_batch)
    use_npu_triton_a2a = use_dcp and backend.use_dsa and _use_npu_dcp_triton_a2a()
    attn = module.attn_mqa_for_dcp_decode if use_dcp else module.attn_mqa
    if use_dcp:
        attn_kwargs["return_softmax_lse"] = True
        if use_npu_triton_a2a:
            attn_kwargs["return_raw_lse_stats"] = True
    attn_output = attn(
        q_nope_out,
        k_nope,
        k_nope,
        forward_batch,
        q_rope=q_pe,
        k_rope=k_pe,
        **attn_kwargs,
    )
    if use_dcp:
        if len(attn_output) == 3:
            attn_output, lse_or_max, softmax_sum = attn_output
        else:
            attn_output, lse_or_max = attn_output
            softmax_sum = None
        attn_output = attn_output.view(
            -1,
            module.num_local_heads * backend.dcp_size,
            module.kv_lora_rank,
        )
        dcp_group = get_parallel().dcp_group
        if use_npu_triton_a2a:
            attn_output = dcp_a2a_reduce_npu_triton(
                attn_output, lse_or_max, dcp_group, softmax_sum=softmax_sum
            )
        elif backend.use_dsa:
            attn_output = cp_lse_ag_out_rs_mla_npu(attn_output, lse_or_max, dcp_group)
        else:
            attn_output = dcp_a2a_lse_reduce(
                attn_output,
                lse_or_max,
                dcp_group,
                is_lse_base_on_e=True,
                comm_backend="a2a",
            )
    return attn_output.view(-1, module.num_local_heads, module.kv_lora_rank)
