"""DSA Q8KV8 sparse prefill on NoPE latents, bf16 KV pools and kpool top-k widths.

Covers the GLM-5.3-Flash geometry: qk_rope_head_dim == 0 (zero-width rope views),
512-dim bf16/raw fp8 KV rows, and kpool top-k rows of width index_topk + kpool - 1 = 2051.
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    concat_cast_kv_fp8_pad,
    dequantize_k_cache,
    gather_cast_kv_fp8_pad_paged,
)
from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_pad
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.dsa_k_cache_reference import _quantize_k_cache_ref

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

FP8 = torch.float8_e4m3fn
NOPE = 512
KPOOL_TOPK_WIDTH = 2048 + 4 - 1
SM_SCALE = 1.0 / math.sqrt(256)


def _fp8_triton_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


def _sm90_available() -> bool:
    return torch.cuda.is_available() and is_sm90_supported()


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


@pytest.mark.skipif(not _fp8_triton_available(), reason="Triton fp8 needs SM>=89")
@pytest.mark.parametrize("rope", [0, 64])
@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("tokens", [1, 437])
def test_concat_and_cast_q_fp8_pad_matches_torch_cast(rope, heads, tokens):
    """NoPE models pass a zero-width q_rope; the rope>0 bytes must stay unchanged."""
    q_nope = (
        (torch.randn(heads, tokens, NOPE, device="cuda") * 0.5)
        .to(torch.bfloat16)
        .transpose(0, 1)
    )
    q_rope = (torch.randn(tokens, heads, 256 + rope, device="cuda") * 0.5).to(
        torch.bfloat16
    )
    q_rope = q_rope.split([256, rope], dim=-1)[1]
    dst = torch.zeros(tokens + 3, 64, NOPE + rope, dtype=FP8, device="cuda")
    # Poison in place: _bytes() would copy the strided heads < 64 slice.
    dst[:, :heads].view(torch.uint8).fill_(0x7F)
    concat_and_cast_q_fp8_pad(dst, q_nope, q_rope, heads)
    expected = torch.cat([q_nope, q_rope], dim=-1).to(FP8)
    assert torch.equal(_bytes(dst[:tokens, :heads]), _bytes(expected))
    assert (_bytes(dst[:, heads:]) == 0).all()


@pytest.mark.skipif(not _fp8_triton_available(), reason="Triton fp8 needs SM>=89")
@pytest.mark.parametrize("rope,pad_rows", [(0, 2176), (64, 2048)])
def test_concat_cast_kv_fp8_pad_writes_rows_and_zero_band(rope, pad_rows):
    tokens = 437
    head = NOPE + rope
    big = torch.empty(tokens + pad_rows + 50, head, dtype=FP8, device="cuda")
    _bytes(big).fill_(0x7F)
    out = big[: tokens + pad_rows]
    k = (torch.randn(tokens, NOPE, device="cuda") * 0.5).to(torch.bfloat16).unsqueeze(1)
    k_rope = (
        (torch.randn(tokens, head, device="cuda") * 0.5)
        .to(torch.bfloat16)[..., NOPE:]
        .unsqueeze(1)
    )
    concat_cast_kv_fp8_pad(out, k, k_rope, tokens)
    expected = torch.cat([k, k_rope], dim=-1).view(tokens, head).to(FP8)
    assert torch.equal(_bytes(out[:tokens]), _bytes(expected))
    assert (_bytes(out[tokens:]) == 0).all()


@pytest.mark.skipif(not _fp8_triton_available(), reason="Triton fp8 needs SM>=89")
@pytest.mark.parametrize("head_dim", [512, 576])
def test_gather_cast_kv_fp8_pad_paged_matches_torch_cast(head_dim):
    """A radix-hit prefix (paged gather) must produce the same fp8 bytes as the
    non-prefix cast of the same rows."""
    slots, rows, pad_rows = 4096, 333, 2176
    pool = (torch.randn(slots, 1, head_dim, device="cuda") * 50).to(torch.bfloat16)
    idx = torch.randint(0, slots, (rows,), dtype=torch.int32, device="cuda")
    idx[:8] = idx[8]
    out = torch.empty(rows + pad_rows, head_dim, dtype=FP8, device="cuda")
    _bytes(out).fill_(0x7F)
    gather_cast_kv_fp8_pad_paged(
        out=out, kv_cache=pool, page_table_1_flattened=idx, nope_dim=NOPE
    )
    expected = pool.view(-1, head_dim)[idx.long()].to(FP8)
    assert torch.equal(_bytes(out[:rows]), _bytes(expected))
    assert (_bytes(out[rows:]) == 0).all()


@pytest.mark.skipif(not _fp8_triton_available(), reason="Triton fp8 needs SM>=89")
@pytest.mark.parametrize("rows", [0, 1, 333])
@pytest.mark.parametrize("row_stride", [512, 1024])
def test_gather_raw_fp8_nope_preserves_bytes_and_zeroes_pad(rows, row_stride):
    slots, pad_rows = 4096, 2176
    pool = (torch.randn(slots, 1, row_stride, device="cuda") * 0.5).to(FP8)
    pool = pool[..., :NOPE]
    idx = torch.randint(0, slots, (rows,), dtype=torch.int32, device="cuda")
    out = torch.empty(rows + pad_rows + 7, NOPE, dtype=FP8, device="cuda")
    out.view(torch.uint8).fill_(0x7F)
    # A later, smaller call reuses the same buffer: stale real rows must be zeroed.
    for current_rows in [rows, rows // 2]:
        gather_cast_kv_fp8_pad_paged(
            out=out[: current_rows + pad_rows],
            kv_cache=pool,
            page_table_1_flattened=idx[:current_rows],
            nope_dim=NOPE,
        )
        expected = pool.view(torch.uint8)[idx[:current_rows].long(), 0, :]
        assert torch.equal(_bytes(out[:current_rows]), expected)
        assert (_bytes(out[current_rows : current_rows + pad_rows]) == 0).all()
    assert (out.view(torch.uint8)[rows + pad_rows :] == 0x7F).all()


@pytest.mark.skipif(not _fp8_triton_available(), reason="Triton fp8 needs SM>=89")
@pytest.mark.parametrize("head_dim,nope_dim", [(576, 512), (528, 512), (256, 256)])
def test_gather_raw_fp8_rejects_other_layouts(head_dim, nope_dim):
    pool = torch.empty(8, 1, head_dim, dtype=FP8, device="cuda")
    out = torch.empty(9, head_dim, dtype=FP8, device="cuda")
    idx = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError):
        gather_cast_kv_fp8_pad_paged(out, pool, idx, nope_dim)


def _make_backend():
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
    backend._glm_q8_shard_q = None
    backend._q8kv8_born_q_stash = None
    backend._q8kv8_born_q_buf = None
    backend._q8kv8_qpad_buf = None
    backend._q8kv8_topk_pad_buf = None
    backend._q8kv8_topk_pad_width = None
    backend._q8kv8_identity_scale = None
    backend._q8kv8_kv_buf = None
    backend._q8kv8_topk_length_enabled = False
    backend._q8kv8_out_bufs = None
    backend.dsa_kv_cache_store_fp8 = False
    backend.kv_lora_rank = NOPE
    return backend


def _make_ragged_case(heads: int, seed: int):
    """Two prefix-extend requests laid out RAGGED: indices address one buffer with
    every request's full context end to end; rows are [picks][tail][-1 ...]."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    seq_lens, extend_lens = [300, 520], [4, 3]
    tokens, kv_rows = sum(extend_lens), sum(seq_lens)
    slots = 2 * kv_rows
    pool = (torch.randn(slots, 1, NOPE, generator=gen, device="cuda") * 0.25).to(
        torch.bfloat16
    )
    flat = torch.randperm(slots, generator=gen, device="cuda")[:kv_rows].to(torch.int32)
    ragged_kv = pool[flat.long(), 0, :]
    indices = torch.full(
        (tokens, KPOOL_TOPK_WIDTH), -1, dtype=torch.int32, device="cuda"
    )
    row, base = 0, 0
    for seq_len, ext in zip(seq_lens, extend_lens):
        for i in range(ext):
            picks = torch.randperm(seq_len, generator=gen, device="cuda")[
                : 1 + (i * 97) % 257
            ]
            indices[row, : picks.numel()] = (picks + base).to(torch.int32)
            # KPool appends real live-tail ids after the 2048 history columns,
            # including when the intervening history slots are invalid.
            indices[row, -3:] = (
                torch.arange(seq_len - 3, seq_len, device="cuda", dtype=torch.int32)
                + base
            )
            row += 1
        base += seq_len
    q_nope = (torch.randn(tokens, heads, NOPE, generator=gen, device="cuda") * 0.25).to(
        torch.bfloat16
    )
    q_rope = q_nope.new_empty((tokens, heads, 0))
    return q_nope, q_rope, pool, flat, ragged_kv, indices


def _torch_reference(q_nope, kv, indices):
    q, kv = q_nope.float(), kv.float()
    out = torch.empty_like(q)
    for i in range(q.shape[0]):
        keys = kv[indices[i][indices[i] >= 0].long()]
        out[i] = torch.softmax((q[i] @ keys.T) * SM_SCALE, dim=-1) @ keys
    return out


@pytest.mark.skipif(not _sm90_available(), reason="Q8KV8 sparse prefill requires SM90")
@pytest.mark.parametrize("heads", [16, 64])
@pytest.mark.parametrize("topk_length", [False, True])
@pytest.mark.parametrize("pool_dtype", [torch.bfloat16, FP8])
def test_q8_helper_nope_pool_kpool_width(heads, topk_length, pool_dtype):
    q_nope, q_rope, pool, flat, ragged_kv, indices = _make_ragged_case(heads, seed=11)
    if pool_dtype == FP8:
        pool = pool.to(FP8)
        # CPU reference uses exactly the quantized values held in the raw pool.
        ragged_kv = pool.to(torch.bfloat16)[flat.long(), 0, :]
    backend = _make_backend()
    backend._q8kv8_topk_length_enabled = topk_length
    common = dict(
        q_nope=q_nope, q_rope=q_rope, v_head_dim=NOPE, sm_scale=SM_SCALE, layer_id=0
    )
    prefix = backend._forward_flashmla_sparse_q8kv8(
        kv_bf16=None,
        page_table_1=indices,
        paged_kv_cache=pool,
        page_table_1_flattened=flat,
        **common,
    ).clone()
    non_prefix = backend._forward_flashmla_sparse_q8kv8(
        kv_bf16=ragged_kv, page_table_1=indices, **common
    ).clone()
    padded = torch.cat(
        (indices, indices.new_full((indices.shape[0], 2176 - KPOOL_TOPK_WIDTH), -1)),
        dim=-1,
    )
    pre_padded = backend._forward_flashmla_sparse_q8kv8(
        kv_bf16=ragged_kv, page_table_1=padded, **common
    ).clone()
    torch.cuda.synchronize()
    assert prefix.shape == (q_nope.shape[0], heads, NOPE)
    assert torch.equal(prefix, non_prefix)
    assert torch.equal(non_prefix, pre_padded)
    ref = _torch_reference(q_nope, ragged_kv, indices)
    assert torch.isfinite(prefix.float()).all()
    assert (prefix.float() - ref).abs().mean().item() < 0.03
    torch.testing.assert_close(prefix.float(), ref, atol=2.5e-1, rtol=3.0e-1)


@pytest.mark.skipif(not _sm90_available(), reason="GLM Q8KV8 prefill requires SM90")
@pytest.mark.parametrize("heads", [4, 64])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("hybrid_swa", [False, True])
def test_glm_q8_dual_bank_prefill(heads, packed, hybrid_swa):
    """Joint softmax must respect request windows, bank scales and masked rows."""
    from sglang.srt.layers.attention.dsa.dsa_loop import (
        check_dual_bank_supported,
        forward_dual_bank_q8,
    )

    torch.manual_seed(23)
    q = (torch.randn(5, heads, 576, device="cuda") * 0.25).bfloat16()
    banks = [
        (torch.randn(12, 1, 576, device="cuda") * scale).bfloat16()
        for scale in [0.4, 0.6]
    ]
    ids = torch.tensor([2, 4, 7, 3, 5, 8, 10], device="cuda", dtype=torch.int32)
    prefix = torch.tensor(
        [[-1] * 4, [0, 1, 2, -1], [-1, 3, -1, -1], [3, 4, 5, 6], [-1] * 4],
        device="cuda",
        dtype=torch.int32,
    )
    mapping = torch.arange(12, device="cuda")
    if hybrid_swa:
        mapping[1:] = mapping[1:].flip(0)
    stored = banks
    if packed:
        banks = [_quantize_k_cache_ref(bank[:, None]).flatten(0, 1) for bank in banks]
        stored = [dequantize_k_cache(bank[:, None]).flatten(0, 1) for bank in banks]
    helper = _make_backend()
    helper.dsa_kv_cache_store_fp8 = packed
    backend = SimpleNamespace(
        _forward_flashmla_sparse_q8kv8=helper._forward_flashmla_sparse_q8kv8
    )
    backend.forward_metadata = SimpleNamespace(
        page_table_1_flattened=ids,
        topk_indices_offset=torch.tensor([0, 0, 3, 3, 0], device="cuda"),
    )
    backend.runner_ids = None
    backend.token_to_kv_pool = SimpleNamespace(
        translate_loc_from_full_to_swa=lambda slots: mapping[slots.long()]
    )
    backend.kv_layers = SimpleNamespace(
        read=lambda layer_id: SimpleNamespace(key=lambda: banks[layer_id]),
        plays=lambda *args: hybrid_swa,
    )
    backend.loop_window_offsets = lambda window, **kwargs: torch.arange(
        1 - window, 1, device="cuda", dtype=torch.int32
    )
    layer = SimpleNamespace(
        layer_id=1, loop_prefix_layer_id=0, loop_window=128, tp_q_head_num=heads
    )
    batch = SimpleNamespace(
        positions=torch.tensor([0, 2, 0, 3, 0], device="cuda"),
        out_cache_loc=torch.tensor([2, 7, 3, 10, 0], device="cuda"),
        attn_cp_metadata=None,
    )
    check_dual_bank_supported(
        layer=layer,
        dsa_impl="flashmla_sparse_q8",
        fused_topk_is_ragged=True,
        packed_kv=packed,
    )
    ref = torch.zeros(5, heads, 512, device="cuda")
    for row, slots in enumerate([[2], [2, 4, 7], [3], [3, 5, 8, 10]]):
        prefix_keys = stored[0][slots if row else [], 0]
        kv = torch.cat([prefix_keys, stored[1][mapping[slots], 0]]).float()
        ref[row] = (q[row].float() @ kv.T * SM_SCALE).softmax(-1) @ kv[:, :512]
    for topk_length in [False, True]:
        helper._q8kv8_topk_length_enabled = topk_length
        out = forward_dual_bank_q8(
            backend,
            layer=layer,
            forward_batch=batch,
            q_nope=q[..., :512],
            q_rope=q[..., 512:],
            prefix_slots=prefix,
            sm_scale=SM_SCALE,
            v_head_dim=512,
        )
        assert (out.float() - ref).abs().mean().item() < 0.01
        torch.testing.assert_close(out.float(), ref, atol=0.06, rtol=0.15)
        assert torch.equal(out[4], torch.zeros_like(out[4]))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
