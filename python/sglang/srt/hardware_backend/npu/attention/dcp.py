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


def is_modelslim_dynamic_int8(proj) -> bool:
    from sglang.srt.layers.quantization.modelslim.schemes import ModelSlimW8A8Int8

    scheme = getattr(proj, "scheme", None)
    return isinstance(scheme, ModelSlimW8A8Int8) and scheme.is_dynamic


def is_modelslim_mxfp8(proj) -> bool:
    from sglang.srt.layers.quantization.modelslim.schemes import ModelSlimMXFP8Scheme

    return isinstance(getattr(proj, "scheme", None), ModelSlimMXFP8Scheme)


def can_replicate_q_with_mla_preprocess(m) -> bool:
    """Check whether MLA preprocessing can use replicated Q for this layer."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not m.has_q_b_proj:
        return False
    q_b = m.q_b_proj
    if is_modelslim_mxfp8(q_b):
        return True
    qkv_a = m.fused_qkv_a_proj_with_mqa
    if isinstance(q_b.quant_method, UnquantizedLinearMethod):
        return (
            q_b.weight.dtype in (torch.bfloat16, torch.float16)
            and qkv_a.weight.dtype == q_b.weight.dtype
        )
    return is_modelslim_dynamic_int8(qkv_a) and is_modelslim_dynamic_int8(q_b)


def gather_modelslim_q_proj(proj, group) -> torch.nn.Module:
    """Gather a ModelSlim projection and its quantization scales."""
    from sglang.srt.hardware_backend.npu.utils import npu_format_cast

    replica = torch.nn.Module()
    replica.input_size = proj.input_size
    replica.scheme = proj.scheme
    replica.quant_method = proj.quant_method
    if is_modelslim_mxfp8(proj):
        # Gather output rows as bytes, then restore the transposed matmul views.
        weight = proj.weight.data.T.view(torch.uint8)
        scale = proj.weight_scale_inv.data.transpose(0, 1)
        weight = group.all_gather(weight, dim=0).view(proj.weight.dtype).T
        scale = group.all_gather(scale, dim=0).transpose(0, 1)
        replica.register_buffer("weight", weight, persistent=False)
        replica.register_buffer("weight_scale_inv", scale, persistent=False)
        return replica

    # ProcessGroupHCCL restores ND before gathering the [in, out] weights.
    # clone() clears the 3-D storage descriptor left by the gather's reshape.
    weight = group.all_gather(proj.weight.data, dim=1).clone()
    scale = group.all_gather(proj.weight_scale.data, dim=0)
    replica.register_buffer("weight", npu_format_cast(weight), persistent=False)
    replica.register_buffer("weight_scale", scale, persistent=False)
    # Only the scale can alias its shard. QuantMatmulWeightNz rejects column
    # slices of the packed INT8 weight.
    n = proj.output_size_per_partition
    proj.weight_scale.data = scale.narrow(0, group.rank_in_group * n, n)
    return replica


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

                    if (
                        attn_output.dtype == torch.float32
                        and weights.dtype != torch.float32
                    ):
                        # DCP requests FP32 local sparse-attention outputs
                        # (return_fp32_out); project them with FP32 weights so
                        # this path does not round the partials back to BF16
                        # before the merge.
                        weights = module._dcp_v_weights_fp32
                        if weights is None and not is_device_stream_capturing(
                            attn_output.device
                        ):
                            weights = module._dcp_v_weights_fp32 = (
                                module._dcp_v_weights.float()
                            )
                    if weights is not None:
                        # Per-head V projection commutes with the LSE-weighted merge.
                        attn_output = batch_matmul_transpose(
                            attn_output, weights, impl="torch_npu"
                        )
            attn_output = cp_lse_ag_out_rs_mla_npu(attn_output, lse, group)
            # The LSE merge keeps the local FP32 precision. Return the query
            # dtype for the model's V projection and output projection.
            return attn_output.to(q_nope_out.dtype)
        else:
            attn_output = dcp_a2a_lse_reduce(
                attn_output,
                lse,
                get_parallel().dcp_group,
                is_lse_base_on_e=True,
                comm_backend="a2a",
            )
    return attn_output.view(-1, module.num_local_heads, module.kv_lora_rank)
