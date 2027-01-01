"""Mounting a quality fusion must not drop an active LoRA adapter's output.

A fused path that multiplies a linear's weight itself sees only the base weight
of a LoRA wrapper. Every fusion in ``_QUALITY_FUSION_HANDLERS`` is either run
below on a site whose linears carry a dynamic adapter, or listed with the
reason its sites cannot drop one, so a new fusion has to pick a side.
"""

import pytest
import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    ERNIE_IMAGE_SM120_GEMM,
    FLUX2_NVFP4_SWIGLU_QUANT,
    FLUX2_SM120_SINGLE_STREAM,
    FUSED_GATE_RMSNORM,
    FUSED_LINEAR_GELU,
    FUSED_LINEAR_SWIGLU,
    FUSED_LN_MODULATE,
    HELIOS_GATED_RESIDUAL,
    HIDREAM_O1_SM120_GEMM,
    HUNYUAN_QKNORM,
    JOY_IMAGE_SM120_GEMM,
    LINGBOT_VIDEO_GATED_RESIDUAL,
    LINGBOT_VIDEO_RMSNORM,
    LONGCAT_SM120_GEMM,
    LTX2_QKNORM_SPLIT_ROPE,
    LTX2_RMS_NORM_MODULATE,
    LTX2_SM120_GEMM,
    MINIMAX_H3_NORM_MODULATE,
    MOSS_IMAGE_SM120_GEMM,
    NVFP4_BIAS_GELU,
    QWEN_IMAGE_ADDED_QKV,
    SANA_VIDEO2_SOFTMAX_ATTENTION,
    SANA_VIDEO_LINEAR_ATTENTION,
    VIDU_S3_FUSED_OPS,
    VIDU_S3_REFINER_SAGE_ATTENTION,
    WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT,
    can_use_linear_gelu,
)
from sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site import (
    can_use_linear_gelu_static,
)
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    BaseLayerWithLoRA,
    wrap_with_lora_layer,
)
from sglang.multimodal_gen.runtime.models.dits.ernie_image import ErnieImageMLP
from sglang.multimodal_gen.runtime.models.dits.flux_2 import (
    Flux2ParallelSelfAttention,
)
from sglang.multimodal_gen.runtime.models.dits.hidream_o1_image import HiDreamO1MLP
from sglang.multimodal_gen.runtime.models.dits.joy_image import MMDoubleStreamBlock
from sglang.multimodal_gen.runtime.models.dits.longcat_image import _LongCatFFN
from sglang.multimodal_gen.runtime.models.dits.ltx_2 import LTX2FeedForward
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3MLP
from sglang.multimodal_gen.runtime.models.dits.moss_image import _Block as _MossBlock
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    QwenImageCrossAttention,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import _WanGELUMLP
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    _QUALITY_FUSION_HANDLERS,
)

DIM = 64
LORA_RANK = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused path runs on CUDA only"
)

# fusion -> why mounting it cannot drop an adapter's output
_ADAPTER_SAFE_FUSIONS = {
    WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT: "norm, modulation and residual only; no linear",
    FLUX2_NVFP4_SWIGLU_QUANT: "fuses only a linear_in that NVFP4 loading marked "
    "ready; a LoRA wrapper carries no such mark",
    NVFP4_BIAS_GELU: "rejects an fc_in without the ModelOpt FP4 method, "
    "which a LoRA wrapper does not expose",
    FUSED_LN_MODULATE: "norm and modulation, no linear",
    LTX2_QKNORM_SPLIT_ROPE: "runs on the projections' outputs",
    LTX2_RMS_NORM_MODULATE: "norm and modulation, no linear",
    FUSED_GATE_RMSNORM: "norm, gate and residual, no linear",
    HUNYUAN_QKNORM: "runs on the projections' outputs",
    LINGBOT_VIDEO_RMSNORM: "norm, no linear",
    LINGBOT_VIDEO_GATED_RESIDUAL: "residual update, no linear",
    HELIOS_GATED_RESIDUAL: "residual update, no linear",
    MINIMAX_H3_NORM_MODULATE: "norm and modulation, no linear",
    SANA_VIDEO_LINEAR_ATTENTION: "runs on the projections' outputs",
    SANA_VIDEO2_SOFTMAX_ATTENTION: "runs on the projections' outputs",
    VIDU_S3_FUSED_OPS: "norm, modulation, SwiGLU+quantize, and QK-RoPE on projections' outputs; no linear weights",
    VIDU_S3_REFINER_SAGE_ATTENTION: "runs on the projections' outputs",
}


def _wan_gelu_mlp():
    site = _WanGELUMLP(DIM, 4 * DIM, prefix="", quant_config=None)
    return site, ("fc_in",), lambda site, x: site(x)


def _qwen_image_added_qkv():
    # only the state _get_added_qkv_projections reads
    site = object.__new__(QwenImageCrossAttention)
    nn.Module.__init__(site)
    site.use_fused_added_qkv = True
    site._unquantized_added_qkv_is_packed = True
    site.to_added_qkv = MergedColumnParallelLinear(DIM, [DIM] * 3, bias=True)
    QWEN_IMAGE_ADDED_QKV.mark(site)
    return (
        site,
        ("to_added_qkv",),
        lambda site, x: torch.cat(site._get_added_qkv_projections(x), dim=-1),
    )


def _minimax_h3_swiglu_mlp():
    arch = MiniMaxH3DiTArchConfig(
        hidden_size=DIM,
        ffn_hidden_size=2 * DIM,
        num_attention_heads=2,
        attention_head_dim=DIM // 2,
    )
    site = MiniMaxH3MLP(arch, quant_config=None, prefix="")
    return site, ("fc1",), lambda site, x: site(x.reshape(-1, DIM)).view_as(x)


def _flux2_sm120_single_stream():
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    site = Flux2ParallelSelfAttention(
        query_dim=DIM,
        num_heads=2,
        dim_head=DIM // 2,
        bias=False,
        out_bias=False,
        mlp_ratio=2.0,
    )

    def _run(site, x):
        with set_forward_context(current_timestep=0, attn_metadata=None):
            return site(x)

    return site, ("to_qkv_mlp_proj", "to_out"), _run


def _ltx2_sm120_gemm_ff():
    site = LTX2FeedForward(dim=DIM, mult=4, bias=True)
    return site, ("proj_in", "proj_out"), lambda site, x: site(x)


def _moss_sm120_gemm_block():
    site = _MossBlock(dim=DIM, ffn_dim=2 * DIM, heads=2)
    return site, ("proj.ffn_up_gate", "proj.ffn_down"), lambda site, x: site._ffn(x)


def _hidream_o1_sm120_gemm_mlp():
    site = HiDreamO1MLP(hidden_size=DIM, intermediate_size=2 * DIM, hidden_act="silu")
    return site, ("gate_up_proj", "down_proj"), lambda site, x: site(x)


def _ernie_image_sm120_gemm_mlp():
    site = ErnieImageMLP(hidden_size=DIM, ffn_hidden_size=2 * DIM)
    return site, ("gate_up_proj", "linear_fc2"), lambda site, x: site(x)


def _longcat_sm120_gemm_ffn():
    site = _LongCatFFN(dim=DIM, mult=4)
    return site, ("net.0.proj", "net.2"), lambda site, x: site(x)


def _joy_image_sm120_gemm_block():
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    site = MMDoubleStreamBlock(hidden_size=DIM, heads_num=2, mlp_width_ratio=2.0)

    def _run(site, x):
        txt = x[:, :16]
        vec = x[:, 0]
        vis_freqs = torch.ones(
            x.shape[1], DIM // 2, device=x.device, dtype=torch.float32
        )
        with set_forward_context(current_timestep=0, attn_metadata=None):
            img_out, _ = site(x, txt, vec, vis_freqs_cis=vis_freqs)
            return img_out

    return (
        site,
        ("img_attn_qkv", "img_attn_proj", "img_mlp.fc_in", "img_mlp.fc_out"),
        _run,
    )


# a site builder returns (site, names of its LoRA-wrappable linears, call)
_LORA_SITES = [
    pytest.param(
        ERNIE_IMAGE_SM120_GEMM,
        _ernie_image_sm120_gemm_mlp,
        id="ernie_image_sm120_gemm",
        marks=requires_cuda,
    ),
    pytest.param(
        FLUX2_SM120_SINGLE_STREAM,
        _flux2_sm120_single_stream,
        id="flux2_sm120_single_stream",
        marks=requires_cuda,
    ),
    pytest.param(
        FUSED_LINEAR_GELU, _wan_gelu_mlp, id="linear_gelu", marks=requires_cuda
    ),
    pytest.param(
        FUSED_LINEAR_SWIGLU,
        _minimax_h3_swiglu_mlp,
        id="linear_swiglu",
        marks=requires_cuda,
    ),
    pytest.param(
        HIDREAM_O1_SM120_GEMM,
        _hidream_o1_sm120_gemm_mlp,
        id="hidream_o1_sm120_gemm",
        marks=requires_cuda,
    ),
    pytest.param(
        JOY_IMAGE_SM120_GEMM,
        _joy_image_sm120_gemm_block,
        id="joy_image_sm120_gemm",
        marks=requires_cuda,
    ),
    pytest.param(
        LONGCAT_SM120_GEMM,
        _longcat_sm120_gemm_ffn,
        id="longcat_sm120_gemm",
        marks=requires_cuda,
    ),
    pytest.param(
        LTX2_SM120_GEMM,
        _ltx2_sm120_gemm_ff,
        id="ltx2_sm120_gemm",
        marks=requires_cuda,
    ),
    pytest.param(
        MOSS_IMAGE_SM120_GEMM,
        _moss_sm120_gemm_block,
        id="moss_image_sm120_gemm",
        marks=requires_cuda,
    ),
    pytest.param(QWEN_IMAGE_ADDED_QKV, _qwen_image_added_qkv, id="qwen_added_qkv"),
]


def _attach_dynamic_lora(site: nn.Module, name: str) -> BaseLayerWithLoRA:
    linear = site.get_submodule(name)
    out_features, in_features = linear.weight.shape
    wrapper = wrap_with_lora_layer(linear, lora_rank=LORA_RANK, lora_alpha=LORA_RANK)
    wrapper.set_lora_weights(
        torch.randn(LORA_RANK, in_features, device=DEVICE, dtype=torch.bfloat16),
        torch.randn(out_features, LORA_RANK, device=DEVICE, dtype=torch.bfloat16) * 0.1,
        merge_weights=False,
    )
    parent_name, _, attr = name.rpartition(".")
    parent = site.get_submodule(parent_name) if parent_name else site
    parent.register_module(attr, wrapper)
    return wrapper


def _site_with_dynamic_lora(make_site):
    torch.manual_seed(0)
    site, linear_names, run = make_site()
    site = site.to(device=DEVICE, dtype=torch.bfloat16)
    for parameter in site.parameters():
        parameter.normal_(mean=0.0, std=0.02)
    wrappers = [_attach_dynamic_lora(site, name) for name in linear_names]
    x = torch.randn(2, 129, DIM, device=DEVICE, dtype=torch.bfloat16)
    return site, wrappers, run, x


def test_every_quality_fusion_has_a_lora_site_or_a_reason():
    with_site = {param.values[0] for param in _LORA_SITES}
    assert with_site.isdisjoint(_ADAPTER_SAFE_FUSIONS)
    unclassified = {fusion for _, fusion in _QUALITY_FUSION_HANDLERS} - (
        with_site | set(_ADAPTER_SAFE_FUSIONS)
    )
    assert not unclassified, (
        "add a LoRA site for these fusions, or say why they cannot drop an "
        f"adapter's output: {sorted(fusion.name for fusion in unclassified)}"
    )


@pytest.mark.parametrize("fusion, make_site", _LORA_SITES)
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_mounted_fusion_keeps_the_dynamic_lora_delta(fusion, make_site):
    site, wrappers, run, x = _site_with_dynamic_lora(make_site)
    reference = run(site, x)
    for wrapper in wrappers:
        wrapper.disable_lora = True
    base_only = run(site, x)
    for wrapper in wrappers:
        wrapper.disable_lora = False
    assert not torch.allclose(reference, base_only, rtol=1e-2, atol=1e-2)

    fusion.mount(site)
    try:
        assert torch.equal(run(site, x), reference)
    finally:
        fusion.unmount(site)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_linear_gelu_guard_follows_the_adapter_state():
    site, (wrapper,), _, x = _site_with_dynamic_lora(_wan_gelu_mlp)
    fusable = torch.cuda.get_device_capability() < (12, 0)
    assert FUSED_LINEAR_GELU.mount(site)
    try:
        assert not can_use_linear_gelu(wrapper, x)
        wrapper.disable_lora = True
        assert can_use_linear_gelu(wrapper, x) == fusable
        wrapper.disable_lora = False
        # merged: the base weight the epilogue reads already holds the update
        wrapper.merge_lora_weights()
        assert can_use_linear_gelu(wrapper, x) == fusable
    finally:
        FUSED_LINEAR_GELU.unmount(site)


@pytest.mark.usefixtures("single_process_model_parallel")
def test_linear_gelu_static_guard_reads_the_wrapped_layer():
    linear = ColumnParallelLinear(
        DIM, 4 * DIM, bias=True, gather_output=False, params_dtype=torch.bfloat16
    )
    wrapper = wrap_with_lora_layer(linear, lora_rank=LORA_RANK, lora_alpha=LORA_RANK)
    assert can_use_linear_gelu_static(wrapper)

    # the per-shard epilogue would skip the cross-rank gather
    linear.gather_output, linear.tp_size = True, 2
    assert not can_use_linear_gelu_static(wrapper)
    linear.gather_output, linear.tp_size = False, 1

    # the epilogue adds the bias the layer hands back to its caller
    linear.skip_bias_add = True
    assert not can_use_linear_gelu_static(wrapper)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_linear_gelu_sm120_production_shape_lora_guard():
    linear = ColumnParallelLinear(
        4096, 16384, bias=True, gather_output=False, params_dtype=torch.bfloat16
    ).to(device="cuda")
    wrapper = wrap_with_lora_layer(linear, lora_rank=LORA_RANK, lora_alpha=LORA_RANK)
    wrapper.set_lora_weights(
        torch.randn(LORA_RANK, 4096, device="cuda", dtype=torch.bfloat16) * 0.01,
        torch.randn(16384, LORA_RANK, device="cuda", dtype=torch.bfloat16) * 0.01,
        merge_weights=False,
    )
    x = torch.empty((2, 6144, 4096), device="cuda", dtype=torch.bfloat16)
    assert not can_use_linear_gelu(wrapper, x)
    wrapper.disable_lora = True
    assert can_use_linear_gelu(wrapper, x)
    wrapper.disable_lora = False
    wrapper.merge_lora_weights()
    assert can_use_linear_gelu(wrapper, x)
