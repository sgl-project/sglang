"""Correctness tests for the DSA indexer fused kernels (DeepSeek-V3.2, ERNIE 5.5).

Covers:
  - fused_q_indexer_rope_first_quant      (Q: rope-first + fp8 quant + head-gate fold)
  - fused_k_indexer_norm_rope             (K: LayerNorm + rope-first -> bf16)
  - fused_k_indexer_norm_rope_store       (K: the above + fp8 quant + paged index-k cache write)

The store kernel is checked for byte-exact equivalence against the un-fused path
(bf16 K kernel + standalone fused_store_index_k_cache), so it needs no fp8
reference. The Q/K math kernels are checked against torch references. Strided
inputs (the non-contiguous wk_weights_proj slices) are checked to match
contiguous inputs (the no-copy path).
"""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.attention.dsa.indexer_k import (
    can_use_fused_k_indexer_norm_store,
    fused_k_indexer_norm_rope,
    fused_k_indexer_norm_rope_store,
    fused_k_indexer_norm_store,
)
from sglang.kernels.ops.attention.dsa.indexer_q import (
    fused_kpool_q_hadamard_quant,
    fused_q_indexer_rope_first_quant,
)
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
    can_use_dsa_fused_store,
    fused_store_index_k_cache,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_cuda_ci

_is_hip = is_hip()

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")

HEAD_DIM = 128
ROPE_DIM = 64
HALF = ROPE_DIM // 2
FP8_MAX = 448.0
PAGE_SIZE = 64
BYTES_PER_TOKEN = HEAD_DIM + 4  # 128 fp8 + 4-byte fp32 scale
EPS = 1e-6
MAX_POS = 8192
# The K kernel accumulates in fp32 and rounds once to bf16, so it may differ
# from an fp32 reference by half a bf16 ulp -- a *relative* bound (bf16 keeps 8
# significand bits), not an absolute one. The randn cos/sin here are unbounded,
# so outputs reach magnitudes where half an ulp is well over 0.05.
BF16_RTOL = 2**-7
BF16_ATOL = 1e-3


def _skip_if_unavailable():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if _is_hip:
        pytest.skip("Indexer fused kernels are CUDA-specific")


def _make_inputs(B, seed=0, pos_dtype=torch.int32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    cos = torch.randn(MAX_POS, HALF, device=dev, generator=g)
    sin = torch.randn(MAX_POS, HALF, device=dev, generator=g)
    cos_sin_cache = torch.cat((cos, sin), dim=-1)
    positions = torch.randint(0, 4096, (B,), device=dev, dtype=pos_dtype, generator=g)
    return cos, sin, cos_sin_cache, positions


def _rope_first(x, cos_p, sin_p):
    """Interleaved complex rope on the leading ROPE_DIM dims (kRopeFirst)."""
    x = x.clone()
    xr = x[..., 0:ROPE_DIM:2].clone()
    xi = x[..., 1:ROPE_DIM:2].clone()
    x[..., 0:ROPE_DIM:2] = xr * cos_p - xi * sin_p
    x[..., 1:ROPE_DIM:2] = xr * sin_p + xi * cos_p
    return x


# ----------------------------------------------------------------------------
# K kernel (-> bf16): LayerNorm + rope-first
# ----------------------------------------------------------------------------
def test_k_norm_rope_matches_reference():
    _skip_if_unavailable()
    dev = "cuda"
    B = 37
    g = torch.Generator(device=dev).manual_seed(1)
    cos, sin, cos_sin_cache, positions = _make_inputs(B)
    key = torch.randn(B, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=g)
    weight = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev, generator=g)
    bias = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev, generator=g)

    out = fused_k_indexer_norm_rope(key, weight, bias, EPS, cos_sin_cache, positions)
    torch.cuda.synchronize()

    normed = torch.nn.functional.layer_norm(
        key.float(), (HEAD_DIM,), weight=weight, bias=bias, eps=EPS
    )
    cp, sp = cos[positions.long()], sin[positions.long()]
    ref = _rope_first(normed, cp, sp)

    torch.testing.assert_close(out.float(), ref, atol=BF16_ATOL, rtol=BF16_RTOL)


# ----------------------------------------------------------------------------
# K kernel + fused store == bf16 K kernel + standalone store (byte-exact).
# Also covers the strided (non-contiguous wk slice) no-copy input path.
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("strided", [False, True])
def test_k_store_matches_unfused(strided):
    _skip_if_unavailable()
    if not can_use_dsa_fused_store(torch.bfloat16, torch.int64, PAGE_SIZE):
        pytest.skip("fused store JIT unavailable")
    dev = "cuda"
    B, n_heads = 41, 64
    cos, sin, cos_sin_cache, positions = _make_inputs(B)
    weight = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev)
    bias = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev)

    if strided:
        # Mimic the fused wk_weights_proj GEMM output: key is kw[:, :head_dim].
        kw = torch.randn(B, HEAD_DIM + n_heads, dtype=torch.bfloat16, device=dev)
        key = kw[:, :HEAD_DIM]
        assert not key.is_contiguous()
    else:
        key = torch.randn(B, HEAD_DIM, dtype=torch.bfloat16, device=dev)

    loc = torch.randperm(B * 4, device=dev)[:B].to(torch.int64)
    num_pages = int(loc.max().item()) // PAGE_SIZE + 2
    buf_ref = torch.zeros(
        num_pages, BYTES_PER_TOKEN * PAGE_SIZE, dtype=torch.uint8, device=dev
    )
    buf_fused = torch.zeros_like(buf_ref)

    key_bf16 = fused_k_indexer_norm_rope(
        key, weight, bias, EPS, cos_sin_cache, positions
    )
    fused_store_index_k_cache(key_bf16, buf_ref, loc, PAGE_SIZE)

    fused_k_indexer_norm_rope_store(
        key, buf_fused, loc, weight, bias, EPS, cos_sin_cache, positions, PAGE_SIZE
    )
    torch.cuda.synchronize()

    assert torch.equal(buf_ref, buf_fused)


@pytest.mark.parametrize(
    "rows,dcp_size,dcp_rank", [(1, 1, 0), (32768, 1, 0), (1024, 4, 3)]
)
def test_k_no_rope_norm_store_matches_unfused(rows, dcp_size, dcp_rank):
    _skip_if_unavailable()
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 no-RoPE indexer dispatch")
    from flashinfer import norm

    device = torch.device("cuda", torch.cuda.current_device())
    if norm._use_cuda_norm(device):
        pytest.skip("Requires the CuTe LayerNorm reduction")
    assert can_use_fused_k_indexer_norm_store(PAGE_SIZE, device)
    assert can_use_dsa_fused_store(torch.bfloat16, torch.int64, PAGE_SIZE)

    # Kimi-K3.1's merged [wk | head gate] projection has 32 gate columns.
    torch.manual_seed(20261122)
    key = torch.randn(rows, HEAD_DIM + 32, dtype=torch.bfloat16, device=device)[
        :, :HEAD_DIM
    ]
    # A singleton row's stride may be normalized to one by DLPack. It
    # is never used to reach a second row; the data pointer stays aligned.
    ref_key = key
    if rows == 1:
        key = key.as_strided((1, HEAD_DIM), (1, 1))
        assert key.stride(0) == 1
    weight = 1 + 0.15 * torch.randn(HEAD_DIM, device=device)
    bias = 0.05 * torch.randn(HEAD_DIM, device=device)
    loc = torch.arange(rows, dtype=torch.int64, device=device)
    if dcp_size > 1:
        loc[::19] = -1

    # Compare full allocations, including unwritten slots and page padding.
    page_bytes = BYTES_PER_TOKEN * PAGE_SIZE
    pages = (rows + PAGE_SIZE * dcp_size - 1) // (PAGE_SIZE * dcp_size) + 1
    ref = torch.full((pages, page_bytes + 32), 165, dtype=torch.uint8, device=device)
    fused = ref.clone()
    normed = norm.layernorm(ref_key, weight, bias, 1e-5)
    fused_store_index_k_cache(
        normed, ref[:, :page_bytes], loc, PAGE_SIZE, dcp_size, dcp_rank
    )

    def run():
        fused_k_indexer_norm_store(
            key,
            fused[:, :page_bytes],
            loc,
            weight,
            bias,
            1e-5,
            PAGE_SIZE,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )

    run()
    torch.cuda.synchronize()
    assert torch.equal(fused, ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    fused.fill_(165)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(fused, ref)


# ----------------------------------------------------------------------------
# Q kernel: rope-first + fp8 quant + head-gate fold
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_q_rope_quant_matches_reference(pos_dtype):
    _skip_if_unavailable()
    dev = "cuda"
    B, n_heads = 37, 64
    cos, sin, cos_sin_cache, positions = _make_inputs(B, pos_dtype=pos_dtype)
    q = torch.randn(B, n_heads, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    weight = torch.randn(B, n_heads, dtype=torch.bfloat16, device=dev)
    weight_scale = 0.137

    q_fp8, weights_out = fused_q_indexer_rope_first_quant(
        q, weight, weight_scale, cos_sin_cache, positions
    )
    torch.cuda.synchronize()

    cp = cos[positions.long()][:, None, :]
    sp = sin[positions.long()][:, None, :]
    ref = _rope_first(q.float(), cp, sp)  # [B, n_heads, 128]
    amax = ref.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax, min=1e-4) / FP8_MAX

    # weights_out[b,h] = weight * weight_scale * scale
    w_ref = weight.float() * weight_scale * scale.squeeze(-1)
    torch.testing.assert_close(weights_out.squeeze(-1), w_ref, atol=1e-3, rtol=1e-3)

    # dequantized q should match the rope result within fp8-e4m3 precision:
    # round-to-nearest with 3 mantissa bits => <= 1/16 relative error, plus one
    # scale step at the bottom of the range.
    deq = q_fp8.float() * scale
    err = (deq - ref).abs()
    assert (err <= 0.0625 * ref.abs() + scale).all(), (
        f"max fp8 dequant error {err.max().item()}"
    )


@pytest.mark.parametrize("tokens", [0, 1, 32, 1024])
def test_kpool_q_hadamard_quant_matches_unfused(tokens):
    _skip_if_unavailable()
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("KPool Q fusion requires SM12x")
    from sglang.kernels.ops.quantization.act_quant_triton import act_quant
    from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    torch.manual_seed(20261121)
    q = torch.randn(tokens, 32, 128, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(tokens, 32, dtype=torch.float32, device="cuda")
    softmax_scale = 128**-0.5
    q8, weights = fused_kpool_q_hadamard_quant(q, gate, softmax_scale)
    if tokens == 0:
        assert q8.shape == q.shape and weights.shape == (0, 32, 1)
        return
    # Keep the BF16 round and quantizer floor; the gate must stay FP32.
    q[0, 0].zero_()
    q[0, 1].mul_(1e-6)
    q[0, 2].add_(64)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q8, weights = fused_kpool_q_hadamard_quant(q, gate, softmax_scale)
    for factor in (1.0, -0.25):
        q.mul_(factor)
        gate.mul_(factor)
        ref_q, scale = act_quant(
            hadamard_transform(q, scale=softmax_scale), 128, "ue8m0"
        )
        ref_weights = gate.unsqueeze(-1) * scale * softmax_scale
        graph.replay()
        torch.testing.assert_close(
            q8.view(torch.uint8), ref_q.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(weights, ref_weights, rtol=0, atol=0)


# ----------------------------------------------------------------------------
# Strided weight (the wk_weights_proj slice) matches contiguous for the Q kernel
# ----------------------------------------------------------------------------
def test_q_strided_weight_matches_contiguous():
    _skip_if_unavailable()
    dev = "cuda"
    B, n_heads = 29, 64
    cos, sin, cos_sin_cache, positions = _make_inputs(B)
    q = torch.randn(B, n_heads, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    # weights_raw = kw[:, head_dim:] is a non-contiguous slice.
    kw = torch.randn(B, HEAD_DIM + n_heads, dtype=torch.bfloat16, device=dev)
    w_strided = kw[:, HEAD_DIM:]
    w_contig = w_strided.contiguous()
    assert not w_strided.is_contiguous()

    a_fp8, a_w = fused_q_indexer_rope_first_quant(
        q, w_strided, 0.137, cos_sin_cache, positions
    )
    b_fp8, b_w = fused_q_indexer_rope_first_quant(
        q, w_contig, 0.137, cos_sin_cache, positions
    )
    torch.cuda.synchronize()
    assert torch.equal(a_fp8, b_fp8)
    assert torch.equal(a_w, b_w)


def test_indexer_uses_replaced_rope_cache_for_fused_kernels():
    _skip_if_unavailable()
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

    dev = "cuda"
    B, n_heads = 7, 64
    old_len = 16
    new_len = 128
    g = torch.Generator(device=dev).manual_seed(123)
    old_cache = torch.randn(old_len, ROPE_DIM, dtype=torch.float32, device=dev)
    cos = torch.randn(new_len, HALF, dtype=torch.float32, device=dev, generator=g)
    sin = torch.randn(new_len, HALF, dtype=torch.float32, device=dev, generator=g)
    grown_cache = torch.cat((cos, sin), dim=-1)
    positions = torch.arange(old_len, old_len + B, device=dev, dtype=torch.int32)

    class DummyRotary:
        pass

    rotary_emb = DummyRotary()
    rotary_emb.cos_sin_cache = old_cache
    indexer = Indexer.__new__(Indexer)
    indexer.rotary_emb = rotary_emb
    assert indexer._indexer_cos_sin_cache.data_ptr() == old_cache.data_ptr()

    rotary_emb.cos_sin_cache = grown_cache
    assert indexer._indexer_cos_sin_cache.data_ptr() == grown_cache.data_ptr()

    key = torch.randn(B, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=g)
    k_weight = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev, generator=g)
    k_bias = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev, generator=g)
    k_out = fused_k_indexer_norm_rope(
        key, k_weight, k_bias, EPS, indexer._indexer_cos_sin_cache, positions
    )

    normed = torch.nn.functional.layer_norm(
        key.float(), (HEAD_DIM,), weight=k_weight, bias=k_bias, eps=EPS
    )
    k_ref = _rope_first(normed, cos[positions.long()], sin[positions.long()])
    torch.testing.assert_close(k_out.float(), k_ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    q = torch.randn(B, n_heads, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=g)
    q_weight = torch.randn(B, n_heads, dtype=torch.bfloat16, device=dev, generator=g)
    weight_scale = 0.137
    q_fp8, weights_out = fused_q_indexer_rope_first_quant(
        q, q_weight, weight_scale, indexer._indexer_cos_sin_cache, positions
    )
    torch.cuda.synchronize()

    q_ref = _rope_first(
        q.float(), cos[positions.long()][:, None, :], sin[positions.long()][:, None, :]
    )
    scale = torch.clamp(q_ref.abs().amax(dim=-1, keepdim=True), min=1e-4) / FP8_MAX
    torch.testing.assert_close(
        weights_out.squeeze(-1),
        q_weight.float() * weight_scale * scale.squeeze(-1),
        atol=1e-3,
        rtol=1e-3,
    )
    assert ((q_fp8.float() * scale - q_ref).abs() <= 0.0625 * q_ref.abs() + scale).all()


def _rope_neox(x, cos_p, sin_p):
    x = x.clone()
    x1 = x[..., :HALF].clone()
    x2 = x[..., HALF:ROPE_DIM].clone()
    x[..., :HALF] = x1 * cos_p - x2 * sin_p
    x[..., HALF:ROPE_DIM] = x2 * cos_p + x1 * sin_p
    return x


def _hadamard(x):
    from scipy.linalg import hadamard

    h = torch.tensor(hadamard(HEAD_DIM), dtype=torch.float32, device=x.device)
    return x @ h * HEAD_DIM**-0.5


def test_neox_hadamard_k_matches_reference():
    _skip_if_unavailable()
    dev = "cuda"
    B = 37
    g = torch.Generator(device=dev).manual_seed(5)
    cos, sin, cos_sin_cache, positions = _make_inputs(B, seed=5)
    key = torch.randn(B, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=g)
    weight = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev, generator=g)
    bias = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev, generator=g)

    out = fused_k_indexer_norm_rope(
        key,
        weight,
        bias,
        EPS,
        cos_sin_cache,
        positions,
        hadamard=True,
        neox_style=True,
    )
    normed = torch.nn.functional.layer_norm(
        key.float(), (HEAD_DIM,), weight=weight, bias=bias, eps=EPS
    )
    ref = _hadamard(_rope_neox(normed, cos[positions.long()], sin[positions.long()]))
    torch.testing.assert_close(out.float(), ref, atol=BF16_ATOL, rtol=BF16_RTOL)


def test_neox_hadamard_k_store_matches_unfused():
    _skip_if_unavailable()
    if not can_use_dsa_fused_store(torch.bfloat16, torch.int64, PAGE_SIZE):
        pytest.skip("fused store JIT unavailable")
    dev = "cuda"
    B, n_heads = 41, 64
    cos, sin, cos_sin_cache, positions = _make_inputs(B, seed=6)
    weight = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev)
    bias = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev)
    kw = torch.randn(B, HEAD_DIM + n_heads, dtype=torch.bfloat16, device=dev)
    key = kw[:, :HEAD_DIM]
    loc = torch.randperm(B * 4, device=dev)[:B].to(torch.int64)
    num_pages = int(loc.max().item()) // PAGE_SIZE + 2
    buf_ref = torch.zeros(
        num_pages, BYTES_PER_TOKEN * PAGE_SIZE, dtype=torch.uint8, device=dev
    )
    buf_fused = torch.zeros_like(buf_ref)
    flags = dict(hadamard=True, neox_style=True)

    key_bf16 = fused_k_indexer_norm_rope(
        key, weight, bias, EPS, cos_sin_cache, positions, **flags
    )
    fused_store_index_k_cache(key_bf16, buf_ref, loc, PAGE_SIZE)
    fused_k_indexer_norm_rope_store(
        key,
        buf_fused,
        loc,
        weight,
        bias,
        EPS,
        cos_sin_cache,
        positions,
        PAGE_SIZE,
        **flags,
    )
    torch.cuda.synchronize()
    assert torch.equal(buf_ref, buf_fused)


def test_neox_hadamard_q_matches_reference():
    _skip_if_unavailable()
    dev = "cuda"
    B, n_heads = 37, 64
    cos, sin, cos_sin_cache, positions = _make_inputs(B, seed=7)
    q = torch.randn(B, n_heads, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    weight = torch.randn(B, n_heads, dtype=torch.bfloat16, device=dev)
    weight_scale = 0.137

    q_fp8, weights_out = fused_q_indexer_rope_first_quant(
        q,
        weight,
        weight_scale,
        cos_sin_cache,
        positions,
        hadamard=True,
        neox_style=True,
    )
    torch.cuda.synchronize()

    ref = _hadamard(
        _rope_neox(
            q.float(),
            cos[positions.long()][:, None, :],
            sin[positions.long()][:, None, :],
        )
    )
    scale = torch.clamp(ref.abs().amax(dim=-1, keepdim=True), min=1e-4) / FP8_MAX
    torch.testing.assert_close(
        weights_out.squeeze(-1),
        weight.float() * weight_scale * scale.squeeze(-1),
        atol=1e-3,
        rtol=1e-3,
    )
    deq = q_fp8.float() * scale
    assert ((deq - ref).abs() <= 0.0625 * ref.abs() + scale).all()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
