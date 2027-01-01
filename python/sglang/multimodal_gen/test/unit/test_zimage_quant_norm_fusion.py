from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    rmsnorm_scale,
    rmsnorm_tanh_residual,
    zimage_qk_rmsnorm_native,
    zimage_qk_rmsnorm_rope_native,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    ZImageRMSNorm,
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
    zimage_native_qk_rmsnorm,
    zimage_native_qk_rmsnorm_rope,
    zimage_rmsnorm_scale,
    zimage_rmsnorm_tanh_mul_add,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


@pytest.mark.usefixtures("single_process_model_parallel")
@pytest.mark.parametrize("fp8", [True, False], ids=["fp8", "bf16"])
def test_zimage_norm_fusion_and_peer_partials(fp8):
    qc = (
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        if fp8
        else None
    )
    block = ZImageTransformerBlock(
        layer_id=0,
        dim=384,
        n_heads=3,
        n_kv_heads=3,
        norm_eps=1e-5,
        qk_norm=True,
        modulation=True,
        quant_config=qc,
        norm_cls=ZImageRMSNorm,
    )
    assert block.enable_zimage_peer_partials is (not fp8)
    blocks = torch.nn.ModuleList([block, block])
    for quality in ("exact", "lossless", "high"):
        batch = SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))
        with set_forward_context(0, None, forward_batch=batch):
            enabled = not fp8 or quality == "high"
            assert block.enable_zimage_native_norm_fusion is enabled
            assert block.attention.enable_zimage_qk_fusion is enabled
            assert ZImageTransformer2DModel._can_defer_block_boundary(blocks) == (
                current_platform.is_cuda() and enabled
            )


def test_zimage_rmsnorm_cast_cache_tracks_weight_updates():
    norm = ZImageRMSNorm(128, eps=1e-5)
    device = norm.weight.device
    cached = norm.weight_for_dtype(device, torch.bfloat16)
    assert cached.dtype == torch.bfloat16
    assert norm.weight_for_dtype(device, torch.bfloat16) is cached

    with torch.no_grad():
        norm.weight.mul_(2.0)
    updated = norm.weight_for_dtype(device, torch.bfloat16)
    assert updated is not cached
    assert torch.equal(updated, norm.weight.bfloat16())

    with torch.inference_mode():
        norm = ZImageRMSNorm(128)
        norm.weight_for_dtype(device, torch.bfloat16)
        norm.weight.mul_(2)
        assert torch.equal(
            norm.weight_for_dtype(device, torch.bfloat16), norm.weight.bfloat16()
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_zimage_fused_norm_and_qk_rope_with_fp32_weights_exact() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    dim = 3840

    def make_norm(width):
        norm = ZImageRMSNorm(width, eps=1e-5).to(device=device, dtype=torch.float32)
        norm.weight.normal_()
        return norm

    norm1, norm2 = make_norm(dim), make_norm(dim)

    x = torch.randn(1, 64, dim, device=device, dtype=torch.bfloat16)
    res = torch.randn(1, 64, dim, device=device, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16) + 1.0

    w1_bf16 = norm1.weight.bfloat16()
    w2_bf16 = norm2.weight.bfloat16()
    y_fused = zimage_rmsnorm_scale(x, scale, norm1, enable_fused=True)
    y_ref = rmsnorm_scale(x, w1_bf16, scale, 1e-5)
    assert torch.equal(y_fused, y_ref)

    res_f, next_f = zimage_rmsnorm_tanh_mul_add(x, gate, res, norm1, True, scale, norm2)
    res_r, next_r = rmsnorm_tanh_residual(x, gate, res, w1_bf16, 1e-5, w2_bf16, scale)
    assert torch.equal(res_f, res_r)
    assert torch.equal(next_f, next_r)

    norm_q, norm_k = make_norm(128), make_norm(128)
    qkv = torch.randn(1, 64, 3 * 3840, device=device, dtype=torch.bfloat16)
    q, k, _ = qkv.split(3840, dim=-1)
    q = q.view(1, 64, 30, 128)
    k = k.view(1, 64, 30, 128)
    wq_bf16, wk_bf16 = norm_q.weight.bfloat16(), norm_k.weight.bfloat16()

    qk_out = zimage_native_qk_rmsnorm(q, k, norm_q, norm_k, 128)
    assert qk_out is not None
    assert torch.equal(qk_out[0], zimage_qk_rmsnorm_native(q, wq_bf16, 1e-5))
    assert torch.equal(qk_out[1], zimage_qk_rmsnorm_native(k, wk_bf16, 1e-5))

    cos_sin = torch.randn(64, 128, device=device, dtype=torch.float32)
    qk_rope = zimage_native_qk_rmsnorm_rope(q, k, norm_q, norm_k, 128, cos_sin)
    ref_rope = zimage_qk_rmsnorm_rope_native(
        q, k, wq_bf16, wk_bf16, 1e-5, cos_sin, None
    )
    assert qk_rope is not None and ref_rope is not None
    assert torch.equal(qk_rope[0], ref_rope[0])
    assert torch.equal(qk_rope[1], ref_rope[1])
