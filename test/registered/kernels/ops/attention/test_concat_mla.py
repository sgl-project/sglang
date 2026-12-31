import itertools
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import triton

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=17, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def torch_concat_mla_k(
    k: torch.Tensor, k_nope: torch.Tensor, k_rope: torch.Tensor
) -> None:
    """Reference PyTorch implementation for concat_mla_k."""
    # k_nope: [num_tokens, num_heads, nope_head_dim]
    # k_rope: [num_tokens, 1, rope_head_dim]
    # k: [num_tokens, num_heads, nope_head_dim + rope_head_dim]
    nope_head_dim = k_nope.shape[-1]
    k[:, :, :nope_head_dim] = k_nope
    # Broadcast k_rope across all heads
    k[:, :, nope_head_dim:] = k_rope.expand(-1, k.shape[1], -1)


def torch_concat_mla_absorb_q(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    """Reference PyTorch implementation for concat_mla_absorb_q."""
    # a: [dim_0, dim_1, a_last_dim]
    # b: [dim_0, dim_1, b_last_dim]
    # out: [dim_0, dim_1, a_last_dim + b_last_dim]
    a_last_dim = a.shape[-1]
    out[:, :, :a_last_dim] = a
    out[:, :, a_last_dim:] = b


def jit_concat_mla_k(
    k: torch.Tensor, k_nope: torch.Tensor, k_rope: torch.Tensor
) -> None:
    """JIT compiled implementation."""
    from sglang.kernels.ops.attention.concat_mla import concat_mla_k

    concat_mla_k(k, k_nope, k_rope)


def jit_concat_mla_absorb_q(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    """JIT compiled implementation - wrapper for test compatibility."""
    from sglang.kernels.ops.attention.concat_mla import concat_mla_absorb_q

    result = concat_mla_absorb_q(a, b)
    out.copy_(result)


# Constants matching the kernel
NUM_LOCAL_HEADS = 128
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
K_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM

A_LAST_DIM = 512
B_LAST_DIM = 64
OUT_LAST_DIM = A_LAST_DIM + B_LAST_DIM

DEVICE = "cuda"
DTYPE = torch.bfloat16

# Test configurations
NUM_TOKENS_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


@pytest.mark.parametrize(
    "num_tokens,num_heads",
    [(0, 12), (1, 12), (17, 12), (257, 24), (19, 8), (65536, 12)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_model_mha_k_concat(num_tokens, num_heads, dtype):
    """Exercise model dispatch with strided KV projection and latent RoPE views."""
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mha

    attn = SimpleNamespace(
        num_local_heads=num_heads,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        current_attention_backend="trtllm_mla",
        kv_cache_dtype="fp8_e4m3",
    )
    kv = torch.randn(num_tokens, num_heads, 256, device="cuda", dtype=dtype)
    latent = torch.randn(num_tokens, 1, 576, device="cuda", dtype=dtype)
    k_nope, k_rope = kv[..., :128], latent[..., 512:]
    expected = torch.empty(num_tokens, num_heads, 192, device="cuda", dtype=dtype)
    torch_concat_mla_k(expected, k_nope, k_rope)
    with patch.object(
        forward_mha,
        "concat_and_cast_mha_k_triton",
        wraps=forward_mha.concat_and_cast_mha_k_triton,
    ) as concat:
        actual = forward_mha.DeepseekMHAForwardMixin._concat_and_cast_mha_k(
            attn, k_nope, k_rope, None
        )
    concat.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_model_mha_k_concat_graph():
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mha

    attn = SimpleNamespace(
        num_local_heads=12,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        current_attention_backend="trtllm_mla",
        kv_cache_dtype="fp8_e4m3",
    )
    kv = torch.randn(17, 12, 256, device="cuda", dtype=torch.bfloat16)
    latent = torch.randn(17, 1, 576, device="cuda", dtype=torch.bfloat16)
    k_nope, k_rope = kv[..., :128], latent[..., 512:]
    concat = forward_mha.DeepseekMHAForwardMixin._concat_and_cast_mha_k
    concat(attn, k_nope, k_rope, None)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = concat(attn, k_nope, k_rope, None)
    for _ in range(2):
        kv.normal_()
        latent.normal_()
        graph.replay()
        expected = torch.empty_like(actual)
        torch_concat_mla_k(expected, k_nope, k_rope)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_model_mha_k_concat_fa3_fp8():
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mha

    attn = SimpleNamespace(
        num_local_heads=12,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        current_attention_backend="fa3",
        kv_cache_dtype="fp8_e4m3",
    )
    k_nope = torch.randn(17, 12, 128, device="cuda", dtype=torch.bfloat16)
    k_rope = torch.randn(17, 1, 64, device="cuda", dtype=torch.bfloat16)
    expected = torch.empty(17, 12, 192, device="cuda", dtype=torch.bfloat16)
    torch_concat_mla_k(expected, k_nope, k_rope)
    with patch.object(
        forward_mha,
        "get_token_to_kv_pool",
        return_value=SimpleNamespace(dtype=torch.float8_e4m3fn),
    ):
        actual = forward_mha.DeepseekMHAForwardMixin._concat_and_cast_mha_k(
            attn, k_nope, k_rope, None
        )
    assert actual.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(
        actual.view(torch.uint8),
        expected.to(actual.dtype).view(torch.uint8),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("num_tokens", NUM_TOKENS_LIST)
def test_concat_mla_k_jit_vs_torch(num_tokens: int) -> None:
    """Test JIT kernel against PyTorch reference."""
    k_jit = torch.empty(
        num_tokens, NUM_LOCAL_HEADS, K_HEAD_DIM, device=DEVICE, dtype=DTYPE
    )
    k_torch = torch.empty(
        num_tokens, NUM_LOCAL_HEADS, K_HEAD_DIM, device=DEVICE, dtype=DTYPE
    )

    k_nope = torch.randn(
        num_tokens, NUM_LOCAL_HEADS, QK_NOPE_HEAD_DIM, device=DEVICE, dtype=DTYPE
    )
    k_rope = torch.randn(num_tokens, 1, QK_ROPE_HEAD_DIM, device=DEVICE, dtype=DTYPE)

    torch_concat_mla_k(k_torch, k_nope, k_rope)
    jit_concat_mla_k(k_jit, k_nope, k_rope)

    triton.testing.assert_close(k_jit, k_torch, atol=0, rtol=0)


DIM_0_LIST = [1, 2, 4, 8, 16, 32]
DIM_1_LIST = [1, 2, 4, 8, 16, 128]


@pytest.mark.parametrize(
    "dim_0,dim_1",
    list(itertools.product(DIM_0_LIST, DIM_1_LIST)),
)
def test_concat_mla_absorb_q_jit_vs_torch(dim_0: int, dim_1: int) -> None:
    """Test JIT kernel against PyTorch reference."""
    a = torch.randn(dim_0, dim_1, A_LAST_DIM, device=DEVICE, dtype=DTYPE)
    b = torch.randn(dim_0, dim_1, B_LAST_DIM, device=DEVICE, dtype=DTYPE)
    out_jit = torch.empty(dim_0, dim_1, OUT_LAST_DIM, device=DEVICE, dtype=DTYPE)
    out_torch = torch.empty(dim_0, dim_1, OUT_LAST_DIM, device=DEVICE, dtype=DTYPE)

    torch_concat_mla_absorb_q(a, b, out_torch)
    jit_concat_mla_absorb_q(a, b, out_jit)

    triton.testing.assert_close(out_jit, out_torch, atol=0, rtol=0)


@pytest.mark.parametrize("dim_0", [1, 7, 64])
def test_concat_mla_absorb_q_jit_into_padded_heads(dim_0: int) -> None:
    """`out` as the real heads of a zero-padded head buffer (a strided view):
    the real heads get the concat, the pad heads stay zero."""
    from sglang.kernels.ops.attention.concat_mla import concat_mla_absorb_q

    heads, padded_heads = 12, 64
    a = torch.randn(dim_0, heads, A_LAST_DIM, device=DEVICE, dtype=DTYPE)
    b = torch.randn(dim_0, heads, B_LAST_DIM, device=DEVICE, dtype=DTYPE)
    buf = torch.zeros(dim_0, padded_heads, OUT_LAST_DIM, device=DEVICE, dtype=DTYPE)
    concat_mla_absorb_q(a, b, out=buf[:, :heads])

    triton.testing.assert_close(
        buf[:, :heads], torch.cat([a, b], dim=-1), atol=0, rtol=0
    )
    assert not buf[:, heads:].any()


FP8 = torch.float8_e4m3fn
requires_fp8_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="float8_e4m3fn concat_and_cast_q_fp8_heads requires CUDA SM89+",
)


@requires_fp8_cuda
@pytest.mark.parametrize("zero_rope", [True, False])
@pytest.mark.parametrize("tokens", [0, 1, 7, 2048])
# (16, 16) = ML4 TP4; (64, 64) = replicated.
@pytest.mark.parametrize("heads,out_heads", [(16, 16), (64, 64)])
def test_concat_and_cast_q_fp8_heads(heads, out_heads, tokens, zero_rope) -> None:
    from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads

    torch.manual_seed(42)
    kv_lora, rope = A_LAST_DIM, B_LAST_DIM
    # Mirror absorbed BMM output: [H, T, kv_lora].transpose(0, 1).
    q_nope = (
        (torch.randn(heads, tokens, kv_lora, device=DEVICE) * 4)
        .to(DTYPE)
        .transpose(0, 1)
    )
    q_rope = torch.randn(tokens, heads, rope, device=DEVICE, dtype=DTYPE) * 2
    sentinel = torch.full(
        (tokens, out_heads, kv_lora + rope), 0x11, device=DEVICE, dtype=torch.uint8
    )
    out = sentinel.clone().view(FP8)

    res = concat_and_cast_q_fp8_heads(out, q_nope, None if zero_rope else q_rope)
    if tokens > 0:
        assert res.data_ptr() == out.data_ptr()

    # Exact reference: torch.cat([q_nope, q_pe], -1).to(fp8) on [:H],
    # leaving padded heads [H:out_heads] untouched at 0x11.
    ref = sentinel.clone()
    q_pe = torch.zeros_like(q_rope) if zero_rope else q_rope
    ref[:, :heads, :kv_lora] = q_nope.to(FP8).view(torch.uint8)
    ref[:, :heads, kv_lora:] = q_pe.to(FP8).view(torch.uint8)
    assert torch.equal(res.view(torch.uint8), ref)


@requires_fp8_cuda
@pytest.mark.parametrize("rope", [0, B_LAST_DIM])
# Prefill CP gathers KV, so it can hold more tokens than Q.
@pytest.mark.parametrize("q_tokens,k_tokens", [(1, 1), (7, 14), (2048, 4096)])
def test_mla_cast_fp8(q_tokens, k_tokens, rope) -> None:
    from sglang.kernels.ops.attention.mla_fp8_cast import (
        mla_cast_fp8,
        mla_cast_fp8_supported,
    )

    torch.manual_seed(42)
    heads = 16
    # Mirror absorbed BMM output: [H, T, kv_lora].transpose(0, 1).
    q_nope = torch.randn(
        heads, q_tokens, A_LAST_DIM, device=DEVICE, dtype=DTYPE
    ).transpose(0, 1)
    q_rope = torch.randn(q_tokens, heads, rope, device=DEVICE, dtype=DTYPE)
    k_nope, k_rope = torch.randn(
        k_tokens, A_LAST_DIM + rope, device=DEVICE, dtype=DTYPE
    ).split([A_LAST_DIM, rope], dim=-1)
    inputs = (q_nope, q_rope, k_nope, k_rope)

    assert mla_cast_fp8_supported(*inputs)
    expected = (torch.cat([q_nope, q_rope], dim=-1), k_nope, k_rope)
    for out, ref in zip(mla_cast_fp8(*inputs), expected, strict=True):
        assert torch.equal(out.view(torch.uint8), ref.to(FP8).view(torch.uint8))


requires_sm90_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="mla_fused_prep requires CUDA SM90+",
)


@requires_sm90_cuda
@pytest.mark.parametrize("q_dim", [1024, 1536])
@pytest.mark.parametrize("tokens", [0, 1, 7, 64])
def test_fused_mla_qka_rmsnorm(q_dim: int, tokens: int) -> None:
    """Fused Q/K-latent RMSNorm matches FP32 reference within 1 BF16 ULP for q_dim 1024 and 1536."""
    from sglang.kernels.ops.attention.mla_fused_prep import fused_mla_qka_rmsnorm

    torch.manual_seed(0)
    latent = torch.randn(tokens, q_dim + 576, device=DEVICE, dtype=DTYPE)
    q_in = latent[:, :q_dim]
    k_in = latent[:, q_dim : q_dim + 512]
    qw = torch.randn(q_dim, device=DEVICE, dtype=DTYPE)
    kw = torch.randn(512, device=DEVICE, dtype=DTYPE)
    q_out, k_out = fused_mla_qka_rmsnorm(q_in, k_in, qw, kw, 1e-6, 1e-6)
    if tokens == 0:
        assert q_out.shape == (0, q_dim) and k_out.shape == (0, 512)
        return
    q_ref = (
        q_in.float()
        * torch.rsqrt(q_in.float().square().mean(-1, keepdim=True) + 1e-6)
        * qw.float()
    ).to(DTYPE)
    k_ref = (
        k_in.float()
        * torch.rsqrt(k_in.float().square().mean(-1, keepdim=True) + 1e-6)
        * kw.float()
    ).to(DTYPE)
    assert (q_out.view(torch.int16) - q_ref.view(torch.int16)).abs().max() <= 1
    assert (k_out.view(torch.int16) - k_ref.view(torch.int16)).abs().max() <= 1


@requires_sm90_cuda
@pytest.mark.parametrize("heads,pad_heads", [(16, 64), (128, 128)])
@pytest.mark.parametrize("tokens", [1, 17])
def test_fused_mla_rope64_kv512_qpad_matches_unfused(
    heads: int, pad_heads: int, tokens: int
) -> None:
    """Fused RoPE64 + KV512 + Q-pad matches unfused rope + set_mla_kv_buffer + concat bit-for-bit."""
    from sglang.kernels.ops.attention.concat_mla import concat_mla_absorb_q
    from sglang.kernels.ops.attention.mla_fused_prep import (
        fused_mla_rope64_kv512_qpad,
    )
    from sglang.kernels.ops.attention.rope import _jit_fused_rope_module
    from sglang.kernels.ops.kvcache.set_mla_kv_buffer import set_mla_kv_buffer

    torch.manual_seed(1)
    q_nope = torch.randn(tokens, heads, 512, device=DEVICE, dtype=DTYPE)
    q_pe = torch.randn(tokens, heads, 64, device=DEVICE, dtype=DTYPE)
    k_nope = torch.randn(tokens, 1, 512, device=DEVICE, dtype=DTYPE)
    k_pe = torch.randn(tokens, 1, 64, device=DEVICE, dtype=DTYPE)
    angles = torch.randn(128, 32, device=DEVICE, dtype=torch.float32)
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
    positions = torch.randint(0, 128, (tokens,), device=DEVICE, dtype=torch.int64)
    out_loc = torch.arange(1, tokens + 1, device=DEVICE, dtype=torch.int64)
    if tokens > 2:
        out_loc[1] = 0

    q_pe_f, k_pe_f = q_pe.clone(), k_pe.clone()
    q_pe_u, k_pe_u = q_pe.clone(), k_pe.clone()
    q_full_f = torch.zeros(tokens, pad_heads, 576, device=DEVICE, dtype=DTYPE)
    q_full_u = torch.zeros_like(q_full_f)
    kv_f = torch.full((tokens + 8, 1, 576), 7.5, device=DEVICE, dtype=DTYPE)
    kv_u = kv_f.clone()

    fused_mla_rope64_kv512_qpad(
        q_nope,
        q_pe_f,
        k_nope,
        k_pe_f,
        cos_sin,
        positions,
        out_loc,
        q_full_f[:, :heads, :],
        kv_f,
        reserved_skip_index=0,
    )
    _jit_fused_rope_module(False, 64, DTYPE, DTYPE).run_rope(
        q_pe_u, k_pe_u, cos_sin, positions
    )
    set_mla_kv_buffer(kv_u, out_loc, k_nope, k_pe_u, reserved_skip_index=0)
    concat_mla_absorb_q(q_nope, q_pe_u, out=q_full_u[:, :heads, :])

    assert torch.equal(q_full_f, q_full_u)
    assert torch.equal(kv_f, kv_u)
    assert torch.equal(q_pe_f, q_pe_u)
    assert torch.equal(k_pe_f, k_pe_u)
    if pad_heads > heads:
        assert not q_full_f[:, heads:, :].any()
    assert (kv_f[0] == 7.5).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
