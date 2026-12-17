"""Ascend collectives and LSE merge for MLA decode context parallelism."""

from __future__ import annotations

from functools import lru_cache

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dcp.comm import (
    all_gather_q_for_mla_decode,
    cp_lse_ag_out_rs_mla_npu,
    dcp_a2a_lse_reduce,
)
from sglang.srt.layers.dcp.layout import remap_dcp_sparse_indices
from sglang.srt.runtime_context import get_parallel, get_server_args

_aiv_context = None


@lru_cache(maxsize=1)
def _same_host(cpu_group):
    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    return all(in_the_same_node_as(cpu_group, source_rank=0))


def initialize_dcp_aiv(max_query_rows, local_heads):
    """Allocate one private window before capture, shared by Q and output."""
    global _aiv_context
    if _aiv_context is not None:
        return _aiv_context
    group = get_parallel().dcp_group
    if group.world_size < 2 or not _same_host(group.cpu_group):
        return None

    from sgl_kernel_npu.operators.attention import DcpAivContext

    cfg = get_server_args()
    width = cfg.speculative_num_draft_tokens or 1
    batch = max(cfg.cuda_graph_bs_decode or [1])
    if cfg.max_running_requests is not None:
        batch = max(
            batch, (cfg.max_running_requests + cfg.attn_dp_size - 1) // cfg.attn_dp_size
        )
    _aiv_context = DcpAivContext(
        group.device_group,
        capacity=max(max_query_rows, batch * width),
        heads_per_rank=local_heads,
    ).initialize()
    return _aiv_context


def can_use_dcp_aiv_q(q_nope, q_rope, *, is_target_verify):
    return (
        envs.SGLANG_NPU_DSA_DCP_AIV_Q.get()
        and is_target_verify
        and q_nope.ndim == q_rope.ndim == 3
        and q_nope.shape[1] > 0
        and q_nope.shape[2] == 512
        and q_rope.shape == (*q_nope.shape[:2], 64)
        and q_nope.dtype == q_rope.dtype == torch.bfloat16
        and q_nope.stride(2) == q_rope.stride(2) == 1
        and all(s % 16 == 0 for s in (*q_nope.stride()[:2], *q_rope.stride()[:2]))
        and q_nope.data_ptr() % 32 == q_rope.data_ptr() % 32 == 0
        and get_parallel().dcp_group.world_size > 1
    )


def gather_mla_dsa_q_npu(q_nope, q_rope, *, fuse_layout, use_aiv):
    if use_aiv:
        context = initialize_dcp_aiv(q_nope.shape[0], q_nope.shape[1])
        if context is not None:
            from sgl_kernel_npu.operators.attention import dcp_aiv_gather_q

            return dcp_aiv_gather_q(q_nope, q_rope, context)
    return all_gather_q_for_mla_decode(q_nope, q_rope, fuse_layout=fuse_layout)


def remap_dcp_sparse_indices_npu(
    topk_indices: torch.Tensor, dcp_size: int, dcp_rank: int, *, fused: bool
) -> torch.Tensor:
    op = getattr(torch.ops.npu, "sgl_dcp_sparse_index_remap", None) if fused else None
    if (
        op is not None
        and topk_indices.device.type == "npu"
        and topk_indices.dtype == torch.int32
        and topk_indices.ndim == 2
        and topk_indices.shape[1] == 2048
        and topk_indices.is_contiguous()
        and dcp_size > 1
        and 0 <= dcp_rank < dcp_size
    ):
        # The operator takes the ownership granularity, not the KV page size.
        return op(topk_indices, dcp_size, dcp_rank, 1)
    return remap_dcp_sparse_indices(topk_indices, dcp_size, dcp_rank)


def _dcp_stats_to_lse(softmax_max, softmax_sum):
    lse = softmax_max.float() + torch.log(softmax_sum.float())
    return lse.permute(1, 0, 2).reshape(lse.shape[1], lse.shape[0] * lse.shape[2])


def _merge_padded_dcp_output(output, lse, group):
    # SFA statistics exclude DP padding. Only real rows participate in the merge.
    rows, heads, width = output.shape
    valid = lse.shape[0]
    if not valid:
        return output.new_zeros((rows, heads // group.world_size, width))
    merged = cp_lse_ag_out_rs_mla_npu(output[:valid], lse, group)
    if valid == rows:
        return merged
    padded = merged.new_zeros((rows, *merged.shape[1:]))
    padded[:valid].copy_(merged)
    return padded


def _merge_dsa_output(output, stats, group, mode, local_heads):
    maxima, sums = stats
    rows, heads, width = output.shape
    use_aiv = (
        mode.is_target_verify()
        and envs.SGLANG_NPU_DSA_DCP_AIV_OUTPUT.get()
        and group.world_size > 1
        and heads == local_heads * group.world_size
    )
    if not (
        (use_aiv or envs.SGLANG_NPU_DSA_DCP_FUSED_A2A.get())
        and (mode.is_decode() or mode.is_target_verify())
        and output.dtype == torch.bfloat16
        and output.is_contiguous()
        and width == 512
        and maxima.dtype == sums.dtype == torch.float32
        and rows > 0
        and maxima.shape[1] == sums.shape[1] == rows
    ):
        return _merge_padded_dcp_output(output, _dcp_stats_to_lse(*stats), group)

    # Both fused paths consume the two FP32 statistics in query-major order.
    maxima = maxima.permute(1, 0, 2).reshape(rows, heads)
    sums = sums.permute(1, 0, 2).reshape(rows, heads)
    if use_aiv and maxima.is_contiguous() and sums.is_contiguous():
        context = initialize_dcp_aiv(rows, local_heads)
        if context is not None:
            from sgl_kernel_npu.operators.attention import dcp_aiv_output_reduce

            return dcp_aiv_output_reduce(output, maxima, sums, context)
    return dcp_a2a_lse_reduce(
        output,
        maxima,
        group,
        is_lse_base_on_e=True,
        comm_backend="a2a",
        softmax_sum=sums,
    )


def get_mla_dcp_backend(backend):
    """Find the full-attention backend behind TBO and hybrid dispatchers."""
    return getattr(backend, "full_attn_backend", backend)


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
    """Run local attention and restore the heads owned by this TP rank."""
    use_dcp = backend.uses_dcp_partial_attention(forward_batch)
    attn = module.attn_mqa_for_dcp_decode if use_dcp else module.attn_mqa
    if use_dcp:
        attn_kwargs["return_softmax_lse"] = True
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
        attn_output, stats = attn_output
        attn_output = attn_output.view(
            -1, module.num_local_heads * backend.dcp_size, module.kv_lora_rank
        )
        group = get_parallel().dcp_group
        if backend.use_dsa:
            attn_output = _merge_dsa_output(
                attn_output,
                stats,
                group,
                forward_batch.forward_mode,
                module.num_local_heads,
            )
        else:
            attn_output = dcp_a2a_lse_reduce(
                attn_output, stats, group, is_lse_base_on_e=True, comm_backend="a2a"
            )
    return attn_output.view(-1, module.num_local_heads, module.kv_lora_rank)
