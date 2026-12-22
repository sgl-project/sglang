# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash monokernels (RFC #43949): the spec and its SGLang glue in
``spec``, and the gfx950 kernel and host runner in ``gfx950``.

Adapted from vLLM's GLM-5.3-Flash MonoKernel decode (vllm-project/vllm at
ca328e297b, Apache-2.0), whose kernel comes from ROCm/aiter#6173 at c39b56c36
(Apache-2.0, Copyright (c) 2025 FlyDSL Project Contributors); each file names its
origin.
"""

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {"srt/configs/mamba_utils.py": ("mamba2_state_dtype",)}

# GLM-5.3-Flash's text-model shapes, routing and activation, which the kernel builds in
HF_CONFIG = dict(
    model_type="glm5_next_text",
    hidden_size=4096,
    vocab_size=154880,
    intermediate_size=12288,
    n_routed_experts=288,
    num_experts_per_tok=8,
    n_shared_experts=1,
    moe_layer_freq=1,
    moe_intermediate_size=2048,
    routed_scaling_factor=2.5,
    scoring_func="sigmoid",
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
    swiglu_limit=10.0,
    mhc=True,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    rms_norm_eps=1e-5,
    num_attention_heads=64,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=256,
    qk_rope_head_dim=0,
    v_head_dim=256,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=2048,
    index_kpool=4,
    index_kpool_compress=True,
    index_kpool_always_select_tail=True,
)
# Its KDA linear attention (``linear_attn_config``)
LINEAR_ATTN_CONFIG = dict(
    num_heads=64,
    head_dim=128,
    short_conv_kernel_size=4,
    gate_lower_bound=-5.0,
)


def checkpoint_reasons(hf_config) -> list[str]:
    """Where ``hf_config``'s text model differs from the shapes the launches build."""
    text = getattr(hf_config, "text_config", hf_config)
    linear = getattr(text, "linear_attn_config", None) or {}
    return [
        f"needs GLM-5.3-Flash's {key} = {want!r}, got {getattr(text, key, None)!r}"
        for key, want in HF_CONFIG.items()
        if getattr(text, key, None) != want
    ] + [
        f"needs GLM-5.3-Flash's linear_attn_config {key} = {want!r}"
        for key, want in LINEAR_ATTN_CONFIG.items()
        if linear.get(key) != want
    ]


def state_dtypes():
    """The KDA state pool's dtypes. GLM-5.3-Flash's cache params name no dtype, so
    SGLang allocates the pool with ``mamba2_state_dtype(None)``: ``--mamba-ssm-dtype``,
    never a ``mamba_ssm_dtype`` in the checkpoint's config."""
    from sglang.srt.configs.mamba_utils import mamba2_state_dtype

    return mamba2_state_dtype(None)


def state_reasons(dtypes) -> list[str]:
    """Whether SGLang's KDA state dtypes (``mamba2_state_dtype``) are ones the launches
    take: the recurrent state f32 or bf16, the conv state bf16."""
    import torch

    if dtypes.temporal in (torch.float32, torch.bfloat16) and (
        dtypes.conv == torch.bfloat16
    ):
        return []
    return [
        f"needs the KDA state in f32 or bf16 and its conv state in bf16, got "
        f"{dtypes.temporal} and {dtypes.conv}"
    ]
