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
    fused_k_indexer_norm_rope,
    fused_k_indexer_norm_rope_store,
    fused_k_indexer_norm_store,
)
from sglang.kernels.ops.attention.dsa.indexer_q import fused_q_indexer_rope_first_quant
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
    can_use_dsa_fused_store,
    fused_store_index_k_cache,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_cuda_ci

_is_hip = is_hip()

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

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


# ----------------------------------------------------------------------------
# Merged wk_weights_proj GEMM on tiny_gemm at decode rows
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16, 24, 32, 64, 256, 257])
def test_wk_weights_tiny_gemm_matches_linear(rows):
    _skip_if_unavailable()
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("tiny_gemm dispatch needs sm90+")
    from sglang.srt.layers.attention.dsa import dsa_indexer
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

    n_heads, hidden = 32, 6144
    n = HEAD_DIM + n_heads
    cap = dsa_indexer._wk_weights_tiny_gemm_max_m(n, hidden)
    assert dsa_indexer._wk_weights_tiny_gemm_max_m(n + 16, hidden) == -1
    assert cap == dsa_indexer._WK_WEIGHTS_TINY_GEMM_MAX_M > 0

    g = torch.Generator(device="cuda").manual_seed(rows)
    w = torch.randn(n, hidden, device="cuda", generator=g).mul_(0.02).bfloat16()
    hs = torch.randn(rows, hidden + 64, device="cuda", generator=g).bfloat16()
    x = hs[:, :hidden]  # row-strided, like a sliced hidden_states

    class _Proj:
        weight = w

        def __call__(self, x):
            return torch.nn.functional.linear(x, w), None

    indexer = Indexer.__new__(Indexer)
    indexer.wk_weights_proj = _Proj()
    indexer.head_dim, indexer.n_heads = HEAD_DIM, n_heads
    indexer.wk_weights_tiny_gemm_max_m = cap

    key, weights_raw = indexer._fused_k_weights(x)
    torch.cuda.synchronize()
    out = torch.cat([key, weights_raw], dim=-1)
    lin = torch.nn.functional.linear(x, w)
    assert out.dtype == lin.dtype == torch.bfloat16 and out.shape == lin.shape

    from sglang.srt.batch_invariant_ops import set_batch_invariant_mode

    # Batch-invariant mode keeps the projection's own GEMM at every row count.
    with set_batch_invariant_mode(True):
        key_bi, weights_bi = indexer._fused_k_weights(x)
        lin_bi = torch.nn.functional.linear(x, w)
    assert torch.equal(torch.cat([key_bi, weights_bi], dim=-1), lin_bi)

    if rows > cap:
        assert torch.equal(out, lin)
        return
    ref = x.float() @ w.float().T
    err = (out.float() - ref).abs().max().item()
    lin_err = (lin.float() - ref).abs().max().item()
    # Both round an fp32 accumulation to bf16 once: half a bf16 ulp of the output.
    assert err <= ref.abs().max().item() * 2**-8 + 1e-6, (err, lin_err)
    assert err <= 2 * lin_err + 1e-6, (err, lin_err)


def test_k_store_pow2_scale():
    """pow2_scale (MX indexer logits): every stored scale is the smallest power of two
    >= max(1e-4, amax) / 448, and the fp8 values are the bf16 key quantized by it."""
    _skip_if_unavailable()
    dev = "cuda"
    B = 53
    _, _, cos_sin_cache, positions = _make_inputs(B, seed=9)
    weight = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev)
    bias = torch.randn(HEAD_DIM, dtype=torch.float32, device=dev)
    key = torch.randn(B, HEAD_DIM, dtype=torch.bfloat16, device=dev) * 4
    loc = torch.randperm(B * 4, device=dev)[:B].to(torch.int64)
    num_pages = int(loc.max().item()) // PAGE_SIZE + 2
    buf = torch.zeros(
        num_pages, BYTES_PER_TOKEN * PAGE_SIZE, dtype=torch.uint8, device=dev
    )
    flags = dict(hadamard=True, neox_style=True)
    fused_k_indexer_norm_rope_store(
        key, buf, loc, weight, bias, EPS, cos_sin_cache, positions, PAGE_SIZE,
        pow2_scale=True, **flags,
    )  # fmt: skip
    key_bf16 = fused_k_indexer_norm_rope(
        key, weight, bias, EPS, cos_sin_cache, positions, **flags
    ).float()
    torch.cuda.synchronize()

    page, off = loc // PAGE_SIZE, loc % PAGE_SIZE
    values = buf[:, : HEAD_DIM * PAGE_SIZE].reshape(num_pages, PAGE_SIZE, HEAD_DIM)
    scales = buf[:, HEAD_DIM * PAGE_SIZE :].contiguous().view(torch.float32)
    got_scale = scales[page, off]
    ref_scale = torch.exp2(
        torch.ceil(torch.log2(key_bf16.abs().amax(-1).clamp(min=1e-4) / FP8_MAX))
    )
    assert torch.equal(got_scale, ref_scale)
    ref_values = (key_bf16 / ref_scale[:, None]).to(torch.float8_e4m3fn)
    assert torch.equal(values[page, off], ref_values.view(torch.uint8))


@pytest.mark.parametrize("hadamard,neox", [(False, False)])
@pytest.mark.parametrize("tokens", [1, 7, 3001])
def test_k_nope_store_matches_identity_rope(hadamard, neox, tokens):
    _skip_if_unavailable()
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(17 + tokens + int(hadamard))
    n_heads = 32
    num_pages = 2 * ((tokens + PAGE_SIZE - 1) // PAGE_SIZE) + 2
    cache0 = torch.full(
        (num_pages, BYTES_PER_TOKEN * PAGE_SIZE), 0xA5, dtype=torch.uint8, device=dev
    )
    loc = torch.randperm(num_pages * PAGE_SIZE, device=dev, generator=g)[:tokens].to(
        torch.int64
    )
    # Non-contiguous wk slice of the merged [wk | weights_proj] GEMM output.
    kw = (
        torch.randn(
            tokens, HEAD_DIM + n_heads, dtype=torch.bfloat16, device=dev, generator=g
        )
        * 3
    )
    key = kw[:, :HEAD_DIM]
    weight = 1.0 + 0.1 * torch.randn(
        HEAD_DIM, dtype=torch.float32, device=dev, generator=g
    )
    bias = 0.1 * torch.randn(HEAD_DIM, dtype=torch.float32, device=dev, generator=g)
    identity_cache = torch.cat(
        [
            torch.ones(MAX_POS, HALF, dtype=torch.float32, device=dev),
            torch.zeros(MAX_POS, HALF, dtype=torch.float32, device=dev),
        ],
        dim=-1,
    )
    positions = torch.randint(
        0, MAX_POS, (tokens,), dtype=torch.int64, device=dev, generator=g
    )
    positions[0] = 0

    out_cache = cache0.clone()
    ref_cache = cache0.clone()
    fused_k_indexer_norm_store(
        key, out_cache, loc, weight, bias, EPS, PAGE_SIZE, hadamard=hadamard
    )
    # Reference: the RoPE store kernel with an identity cos/sin table (no rotation).
    fused_k_indexer_norm_rope_store(
        key,
        ref_cache,
        loc,
        weight,
        bias,
        EPS,
        identity_cache,
        positions,
        PAGE_SIZE,
        hadamard=hadamard,
        neox_style=neox,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_cache, ref_cache)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
