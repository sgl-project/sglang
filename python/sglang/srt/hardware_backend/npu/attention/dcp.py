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
from sglang.srt.runtime_context import get_parallel, get_server_args

_aiv_context = None
_aiv_gather_q = None
_aiv_output_reduce = None


@lru_cache(maxsize=1)
def _same_host(cpu_group):
    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    return all(in_the_same_node_as(cpu_group, source_rank=0))


def initialize_dcp_aiv(max_query_rows, local_heads):
    """Initialize stable HCCL windows outside graph capture."""
    global _aiv_context, _aiv_gather_q, _aiv_output_reduce
    if not (
        envs.SGLANG_NPU_DSA_DCP_AIV_Q.get() or envs.SGLANG_NPU_DSA_DCP_AIV_OUTPUT.get()
    ):
        return None
    group = get_parallel().dcp_group
    if group.world_size < 2:
        return None
    if _aiv_context is None:
        from sgl_kernel_npu.operators.attention import (
            DcpAivContext,
            dcp_aiv_gather_q,
            dcp_aiv_output_reduce,
        )

        if not _same_host(group.cpu_group):
            return None
        cfg = get_server_args()
        width = cfg.speculative_num_draft_tokens or 1
        graph_bs = max(cfg.cuda_graph_bs_decode or [1])
        requests = (
            (cfg.max_running_requests + cfg.attn_dp_size - 1) // cfg.attn_dp_size
            if cfg.max_running_requests is not None
            else graph_bs
        )
        capacity = max(max_query_rows, graph_bs * width, requests * width)
        _aiv_context = DcpAivContext(
            group.device_group, capacity=capacity, heads_per_rank=local_heads
        ).initialize()
        _aiv_gather_q = dcp_aiv_gather_q
        _aiv_output_reduce = dcp_aiv_output_reduce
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


def gather_mla_dsa_q_npu(q_nope, q_rope, *, fuse_layout, is_target_verify):
    if can_use_dcp_aiv_q(q_nope, q_rope, is_target_verify=is_target_verify):
        context = initialize_dcp_aiv(q_nope.shape[0], q_nope.shape[1])
        if context is not None:
            return _aiv_gather_q(q_nope, q_rope, context)
    return all_gather_q_for_mla_decode(q_nope, q_rope, fuse_layout=fuse_layout)


def _dcp_stats_to_lse(softmax_max, softmax_sum):
    lse = softmax_max.float() + torch.log(softmax_sum.float())
    return lse.permute(1, 0, 2).reshape(lse.shape[1], lse.shape[0] * lse.shape[2])


def _merge_padded_dcp_output(output, lse, group):
    # SFA statistics cover real rows, while DP may pad the outer output tensor.
    padded_rows, real_rows = output.shape[0], lse.shape[0]
    if not real_rows:
        return output.new_zeros(
            (padded_rows, output.shape[1] // group.world_size, output.shape[2])
        )
    merged = cp_lse_ag_out_rs_mla_npu(output[:real_rows], lse, group)
    if real_rows != padded_rows:
        padded = merged.new_zeros((padded_rows, *merged.shape[1:]))
        padded[:real_rows].copy_(merged)
        return padded
    return merged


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
    """Run local attention, merge DCP partials, and restore this TP rank's heads.

    DSA folds its softmax-stat conversion into the compact Triton A2A pack.
    """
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
        attn_output, attn_stats = attn_output
        attn_output = attn_output.view(
            -1,
            module.num_local_heads * backend.dcp_size,
            module.kv_lora_rank,
        )
        group = get_parallel().dcp_group
        if backend.use_dsa:
            softmax_max, softmax_sum = attn_stats
            mode = forward_batch.forward_mode
            use_aiv_output = (
                envs.SGLANG_NPU_DSA_DCP_AIV_OUTPUT.get()
                and mode.is_target_verify()
                and group.world_size > 1
                and attn_output.shape[1:]
                == (module.num_local_heads * group.world_size, 512)
            )
            fuse_stats = (
                (envs.SGLANG_NPU_DSA_DCP_FUSED_A2A.get() or use_aiv_output)
                and (mode.is_decode() or mode.is_target_verify())
                and attn_output.dtype == torch.bfloat16
                and attn_output.is_contiguous()
                and attn_output.shape[-1] == 512
                and softmax_max.dtype == softmax_sum.dtype == torch.float32
                and softmax_max.shape[1] == softmax_sum.shape[1] == attn_output.shape[0]
                and attn_output.shape[0] > 0
            )
            if not fuse_stats:
                lse = _dcp_stats_to_lse(softmax_max, softmax_sum)
                attn_output = _merge_padded_dcp_output(attn_output, lse, group)
                return attn_output.view(-1, module.num_local_heads, module.kv_lora_rank)
            lse_or_max = softmax_max.permute(1, 0, 2).reshape(attn_output.shape[:2])
            softmax_sum = softmax_sum.permute(1, 0, 2).reshape(attn_output.shape[:2])
            if (
                use_aiv_output
                and lse_or_max.is_contiguous()
                and softmax_sum.is_contiguous()
            ):
                context = initialize_dcp_aiv(
                    attn_output.shape[0], module.num_local_heads
                )
                if context is not None:
                    return _aiv_output_reduce(
                        attn_output, lse_or_max, softmax_sum, context
                    )
        else:
            lse_or_max, softmax_sum = attn_stats, None
        attn_output = dcp_a2a_lse_reduce(
            attn_output,
            lse_or_max,
            group,
            is_lse_base_on_e=True,
            comm_backend="a2a",
            softmax_sum=softmax_sum,
        )
    return attn_output.view(-1, module.num_local_heads, module.kv_lora_rank)
