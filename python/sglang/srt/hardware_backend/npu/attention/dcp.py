"""Ascend collectives and LSE merge for MLA decode context parallelism."""

from __future__ import annotations

import torch

from sglang.srt.layers.dcp.comm import (
    cp_lse_ag_out_rs_mla_npu,
    dcp_a2a_lse_reduce,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_device_stream_capturing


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

    Device-specific arguments stay with the caller. DSA retains its Ascend
    attention-update merge; dense MLA retains the compact Triton A2A merge.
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
        attn_output, lse = attn_output
        attn_output = attn_output.view(
            -1,
            module.num_local_heads * backend.dcp_size,
            module.kv_lora_rank,
        )
        if backend.use_dsa:
            if isinstance(lse, tuple):
                verify = backend.forward_metadata.dcp_verify
                maxima, sums = (x.transpose(0, 1).flatten(1).contiguous() for x in lse)
                return verify.ops.dcp_aiv_output_reduce(
                    attn_output.contiguous(), maxima, sums, verify.context
                )
            group = get_parallel().dcp_group
            if (
                attn_output.shape[0] >= 512
                and module.dcp_v_preproject
                and (
                    forward_batch.forward_mode.is_decode()
                    or forward_batch.forward_mode.is_target_verify()
                )
                and module.w_vc.dtype == torch.bfloat16
                and module.v_head_dim < module.kv_lora_rank
            ):
                weights = module._dcp_v_weights
                # Gather once during warmup or eager execution, outside graph capture.
                if weights is None and not is_device_stream_capturing(
                    attn_output.device
                ):
                    weights = module._prepare_dcp_v_weights(group)
                if weights is not None:
                    from sgl_kernel_npu.operators.matmul import batch_matmul_transpose

                    # Per-head V projection commutes with the LSE-weighted merge.
                    attn_output = batch_matmul_transpose(
                        attn_output, weights, impl="torch_npu"
                    )
            return cp_lse_ag_out_rs_mla_npu(attn_output, lse, group)
        else:
            attn_output = dcp_a2a_lse_reduce(
                attn_output,
                lse,
                get_parallel().dcp_group,
                is_lse_base_on_e=True,
                comm_backend="a2a",
            )
    return attn_output.view(-1, module.num_local_heads, module.kv_lora_rank)
