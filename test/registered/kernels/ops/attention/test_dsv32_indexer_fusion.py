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


@pytest.mark.parametrize("hadamard,neox", [(False, False), (True, True)])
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


def test_k_nope_store_dispatch_skips_hadamard_for_non_neox():
    """ML4's NoPE index-K fused store (non-neox, apply_hadamard=True) must not Hadamard-rotate K."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.layers.attention.dsa import dsa_indexer as dsa_indexer_mod
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.layernorm import LayerNorm

    _skip_if_unavailable()
    if not can_use_dsa_fused_store(torch.bfloat16, torch.int64, PAGE_SIZE):
        pytest.skip("fused store JIT unavailable")

    dev = "cuda"
    tokens = 19
    g = torch.Generator(device=dev).manual_seed(31)
    num_pages = 3
    cache0 = torch.full(
        (num_pages, BYTES_PER_TOKEN * PAGE_SIZE), 0xA5, dtype=torch.uint8, device=dev
    )
    loc = torch.randperm(num_pages * PAGE_SIZE, device=dev, generator=g)[:tokens].to(
        torch.int64
    )
    key = torch.randn(tokens, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=g)
    positions = torch.arange(tokens, dtype=torch.int64, device=dev)

    # ML4 shape: NoPE (skip_rope) with fusion, not neox (fused_indexer_hadamard=False).
    indexer = object.__new__(Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.skip_rope = True
    indexer.use_dsa_indexer_fusion = True
    indexer.is_neox_style = False
    indexer.apply_hadamard = True
    indexer.fused_indexer_hadamard = False
    indexer.fp4_index_k = False
    indexer.k_norm = LayerNorm(HEAD_DIM, eps=EPS, dtype=torch.float32).to(dev)
    with torch.no_grad():
        indexer.k_norm.weight.copy_(
            1.0 + 0.1 * torch.randn(HEAD_DIM, device=dev, generator=g)
        )
        indexer.k_norm.bias.copy_(0.1 * torch.randn(HEAD_DIM, device=dev, generator=g))

    buf_fused = cache0.clone()
    buf_unfused = cache0.clone()
    buf_expected = cache0.clone()
    active_buf = [buf_fused]
    pool = SimpleNamespace(
        index_page_size=PAGE_SIZE,
        get_index_k_with_scale_buffer=lambda layer_id: active_buf[0],
    )
    fb = SimpleNamespace(out_cache_loc=loc)

    with (
        patch.object(dsa_indexer_mod, "get_token_to_kv_pool", return_value=pool),
        patch.object(dsa_indexer_mod, "dsa_shards_index_k", return_value=False),
    ):
        indexer._fused_k_prepare_and_store(
            key, positions, fb, layer_id=0, act_quant=None, out_cache_loc=loc
        )
        active_buf[0] = buf_unfused
        indexer._store_index_k_cache(
            forward_batch=fb,
            layer_id=0,
            key=indexer.k_norm(key),
            act_quant=None,
            out_cache_loc=loc,
        )

    fused_k_indexer_norm_store(
        key,
        buf_expected,
        loc,
        indexer.k_norm.weight,
        indexer.k_norm.bias,
        EPS,
        PAGE_SIZE,
        hadamard=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(buf_fused, buf_expected)

    # Dequantized values at written slots must match the unrotated _store_index_k_cache path.
    def _dequant_written(buf: torch.Tensor) -> torch.Tensor:
        pages = loc // PAGE_SIZE
        offs = loc % PAGE_SIZE
        q = (
            buf[:, : HEAD_DIM * PAGE_SIZE]
            .reshape(num_pages, PAGE_SIZE, HEAD_DIM)
            .view(torch.float8_e4m3fn)
        )
        s = buf[:, HEAD_DIM * PAGE_SIZE :].contiguous().view(torch.float32)
        return q[pages, offs].float() * s[pages, offs].unsqueeze(-1)

    deq_fused = _dequant_written(buf_fused)
    deq_unfused = _dequant_written(buf_unfused)
    torch.testing.assert_close(deq_fused, deq_unfused, rtol=0.1, atol=0.15)


def test_k_nope_store_dispatch_without_fusion_uses_unfused_store():
    """A NoPE indexer without fusion (Kimi K3.1) must store index K through
    _store_index_k_cache, not the fused NoPE store sized for ML4's FP8 pages."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from sglang.srt.layers.attention.dsa import dsa_indexer as dsa_indexer_mod
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

    indexer = object.__new__(Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.skip_rope = True
    indexer.use_dsa_indexer_fusion = False
    indexer.is_neox_style = indexer.fused_indexer_hadamard = True
    indexer.apply_hadamard = indexer.fp4_index_k = False
    indexer.k_norm = MagicMock(side_effect=lambda k: k * 2)
    indexer._store_index_k_cache = MagicMock()
    key = torch.randn(3, HEAD_DIM)
    loc = torch.arange(3)
    fused_store = MagicMock()
    with (
        patch.object(dsa_indexer_mod, "_is_cuda", True),
        patch.object(
            dsa_indexer_mod, "fused_k_indexer_norm_store", fused_store, create=True
        ),
        patch.object(dsa_indexer_mod, "can_use_dsa_fused_store", return_value=True),
        patch.object(dsa_indexer_mod, "dsa_shards_index_k", return_value=False),
        patch.object(
            dsa_indexer_mod,
            "get_token_to_kv_pool",
            return_value=SimpleNamespace(index_page_size=PAGE_SIZE),
        ),
        patch.object(
            dsa_indexer_mod,
            "_index_k_write_targets",
            return_value=[(torch.empty(0), loc, None)],
        ),
    ):
        indexer._fused_k_prepare_and_store(
            key, loc, SimpleNamespace(out_cache_loc=loc), layer_id=0, act_quant=None
        )
    fused_store.assert_not_called()
    indexer._store_index_k_cache.assert_called_once()
    kwargs = indexer._store_index_k_cache.call_args.kwargs
    torch.testing.assert_close(kwargs["key"], key * 2)
    assert kwargs["out_cache_loc"] is loc


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
