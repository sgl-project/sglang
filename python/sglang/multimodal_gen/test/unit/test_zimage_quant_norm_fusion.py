import pytest
import torch

from sglang.kernels.ops.diffusion import (
    rmsnorm_scale,
    rmsnorm_tanh_residual,
    zimage_qk_rmsnorm_native,
    zimage_qk_rmsnorm_rope_native,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    ZImageRMSNorm,
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
    zimage_native_qk_rmsnorm,
    zimage_native_qk_rmsnorm_rope,
    zimage_rmsnorm_scale,
    zimage_rmsnorm_tanh_mul_add,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


def test_quantized_zimage_enables_norm_and_qk_fusion_without_peer_partials() -> None:
    qc = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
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
    assert block.enable_zimage_native_norm_fusion is True
    assert block.enable_zimage_peer_partials is False
    assert block.attention.enable_zimage_qk_fusion is True

    bf16_block = ZImageTransformerBlock(
        layer_id=0,
        dim=384,
        n_heads=3,
        n_kv_heads=3,
        norm_eps=1e-5,
        qk_norm=True,
        modulation=True,
        quant_config=None,
        norm_cls=ZImageRMSNorm,
    )
    assert bf16_block.enable_zimage_native_norm_fusion is True
    assert bf16_block.enable_zimage_peer_partials is True
    assert bf16_block.attention.enable_zimage_qk_fusion is True

    if torch.cuda.is_available():
        blocks = torch.nn.ModuleList([block, block])
        assert ZImageTransformer2DModel._can_defer_block_boundary(blocks) is True


def test_zimage_rmsnorm_weight_for_dtype_cache_and_invalidation() -> None:
    norm = ZImageRMSNorm(128, eps=1e-5)
    assert norm.weight.dtype == torch.float32
    w1 = norm.weight_for_dtype(torch.device("cpu"), torch.bfloat16)
    w2 = norm.weight_for_dtype(torch.device("cpu"), torch.bfloat16)
    assert w1.dtype == torch.bfloat16
    assert w1 is w2

    # Mutating the parameter invalidates the cached cast automatically.
    with torch.no_grad():
        norm.weight.mul_(2.0)
    w3 = norm.weight_for_dtype(torch.device("cpu"), torch.bfloat16)
    assert w3 is not w1
    assert torch.equal(w3, norm.weight.data.to(torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zimage_fused_norm_and_qk_rope_with_fp32_weights_exact() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    dim = 3840
    norm1 = ZImageRMSNorm(dim, eps=1e-5).to(device=device, dtype=torch.float32)
    norm2 = ZImageRMSNorm(dim, eps=1e-5).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        norm1.weight.copy_(torch.randn(dim, device=device, dtype=torch.float32))
        norm2.weight.copy_(torch.randn(dim, device=device, dtype=torch.float32))

    x = torch.randn(1, 64, dim, device=device, dtype=torch.bfloat16)
    res = torch.randn(1, 64, dim, device=device, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16) + 1.0

    # Matches native BF16 Triton kernels bit-for-bit when weights are stored in FP32.
    w1_bf16 = norm1.weight.data.to(torch.bfloat16).contiguous()
    w2_bf16 = norm2.weight.data.to(torch.bfloat16).contiguous()
    y_fused = zimage_rmsnorm_scale(x, scale, norm1, enable_fused=True)
    y_ref = rmsnorm_scale(x, w1_bf16, scale, 1e-5)
    assert torch.equal(y_fused, y_ref)

    res_f, next_f = zimage_rmsnorm_tanh_mul_add(x, gate, res, norm1, True, scale, norm2)
    res_r, next_r = rmsnorm_tanh_residual(x, gate, res, w1_bf16, 1e-5, w2_bf16, scale)
    assert torch.equal(res_f, res_r)
    assert torch.equal(next_f, next_r)

    # Fused QK RMSNorm & QK RMSNorm+RoPE accept FP32 norm weights cleanly and match bit-for-bit.
    norm_q = ZImageRMSNorm(128, eps=1e-5).to(device=device, dtype=torch.float32)
    norm_k = ZImageRMSNorm(128, eps=1e-5).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        norm_q.weight.copy_(torch.randn(128, device=device, dtype=torch.float32))
        norm_k.weight.copy_(torch.randn(128, device=device, dtype=torch.float32))
    qkv = torch.randn(1, 64, 3 * 3840, device=device, dtype=torch.bfloat16)
    q, k, _ = qkv.split(3840, dim=-1)
    q = q.view(1, 64, 30, 128)
    k = k.view(1, 64, 30, 128)
    wq_bf16 = norm_q.weight.data.to(torch.bfloat16).contiguous()
    wk_bf16 = norm_k.weight.data.to(torch.bfloat16).contiguous()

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_bf16_rmsnorm_fp32_accumulation_matches_eager_exact() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    dim = 3840
    norm1 = ZImageRMSNorm(dim, eps=1e-5).to(device=device, dtype=torch.float32)
    norm2 = ZImageRMSNorm(dim, eps=1e-5).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        norm1.weight.copy_(torch.randn(dim, device=device, dtype=torch.float32))
        norm2.weight.copy_(torch.randn(dim, device=device, dtype=torch.float32))
    x = torch.randn(1, 256, dim, device=device, dtype=torch.bfloat16)
    res = torch.randn(1, 256, dim, device=device, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16) * 0.5
    scale = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16) * 0.3 + 1.0

    y_fused = zimage_rmsnorm_scale(x, scale, norm1, enable_fused=True)
    y_eager = norm1(x) * scale
    assert torch.equal(y_fused, y_eager)

    res_f, nxt_f = zimage_rmsnorm_tanh_mul_add(x, gate, res, norm1, True, scale, norm2)
    res_e = res + torch.tanh(gate) * norm1(x)
    nxt_e = norm2(res_e) * scale
    assert torch.equal(res_f, res_e)
    assert torch.equal(nxt_f, nxt_e)
