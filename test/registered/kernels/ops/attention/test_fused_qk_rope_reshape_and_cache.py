"""Parity tests for fused_qk_rope_reshape_and_cache against a torch reference.

The kernel applies RoPE to Q and K, writes K/V into the KV cache and zeroes a
companion buffer. These tests pin its numerics across the supported cache
layouts (flash, paged, value-shuffle), rotary styles and cache dtypes, and cover
the slot-mapping edge cases: a padding row (-1) and a slot_mapping shorter than
the token count must never resolve to a KV cache write.
"""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache import (
    fused_qk_rope_reshape_and_cache,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)

FP8 = torch.float8_e4m3fn
DEVICE = "cuda"


def _rope_reference(
    x: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor, is_neox: bool
) -> torch.Tensor:
    """RoPE for a [T, H, D] float32 input, mirroring the kernel's frequency map."""
    dim = x.shape[-1]
    reuse = cos_sin.shape[-1] // 2 == dim // 2
    freq = dim // 2 if reuse else dim
    idx = torch.arange(dim, device=x.device)
    if reuse:
        idx = torch.where(idx >= dim // 2, idx - dim // 2, idx) if is_neox else idx // 2
    cos = cos_sin[pos][:, idx]
    sin = cos_sin[pos][:, idx + freq]
    if is_neox:
        rotated = torch.cat([-x[..., dim // 2 :], x[..., : dim // 2]], dim=-1)
    else:
        rotated = torch.stack([-x[..., 1::2], x[..., 0::2]], dim=-1).reshape(x.shape)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def _cache_ulp(dtype: torch.dtype, expected: torch.Tensor) -> torch.Tensor:
    """One representable step of the cache dtype, used as the write tolerance."""
    magnitude = expected.float().abs()
    if dtype is FP8:
        return torch.maximum(magnitude * 2**-3, torch.full_like(magnitude, 2**-9))
    if dtype == torch.float16:
        return magnitude * 2**-10 + 2**-24
    return magnitude * 2**-7 + 2**-30


def _make_case(
    *,
    dim=128,
    q_heads=8,
    kv_heads=1,
    tokens=5,
    block_size=16,
    blocks=8,
    flash=True,
    shuffle=False,
    x_size=8,
    is_neox=True,
    reuse=True,
    q_dtype=torch.bfloat16,
    cache_dtype=FP8,
    seed=0,
):
    torch.manual_seed(seed)
    freq_dim = dim // 2 if reuse else dim
    q = torch.randn(tokens, q_heads, dim, device=DEVICE, dtype=q_dtype)
    k = torch.randn(tokens, kv_heads, dim, device=DEVICE, dtype=q_dtype)
    v = torch.randn(tokens, kv_heads, dim, device=DEVICE, dtype=q_dtype)
    pos = torch.randint(0, 32, (tokens,), device=DEVICE, dtype=torch.int64)
    cos_sin = torch.randn(64, 2 * freq_dim, device=DEVICE, dtype=torch.float32)
    cos_sin = cos_sin / cos_sin.norm(dim=-1, keepdim=True)
    slots = torch.randperm(blocks * block_size, device=DEVICE)[:tokens].to(torch.int64)

    if flash:
        key_cache = torch.zeros(
            blocks, block_size, kv_heads, dim, device=DEVICE, dtype=cache_dtype
        )
        value_cache = torch.zeros(
            blocks, block_size, kv_heads, dim, device=DEVICE, dtype=cache_dtype
        )
    else:
        key_cache = torch.zeros(
            blocks, kv_heads, dim // x_size, block_size, x_size, device=DEVICE
        ).to(cache_dtype)
        if shuffle:
            value_cache = torch.zeros(
                blocks, kv_heads, block_size // x_size, dim, x_size, device=DEVICE
            ).to(cache_dtype)
        else:
            value_cache = torch.zeros(
                blocks, kv_heads, dim, block_size, device=DEVICE
            ).to(cache_dtype)
    return dict(
        q=q,
        k=k,
        v=v,
        pos=pos,
        cos_sin=cos_sin,
        slot_mapping=slots,
        key_cache=key_cache,
        value_cache=value_cache,
        block_size=block_size,
        is_neox=is_neox,
        flash=flash,
        shuffle=shuffle,
        x_size=x_size,
    )


def _expected_cache(case, key_src, value_src, k_scale, v_scale):
    """Reference caches; only slots present in slot_mapping are written."""
    dim = key_src.shape[-1]
    kv_heads = key_src.shape[1]
    block_size = case["block_size"]
    key_exp = torch.zeros_like(case["key_cache"])
    value_exp = torch.zeros_like(case["value_cache"])
    for token, slot in enumerate(case["slot_mapping"].tolist()):
        if slot < 0:
            continue
        block, offset = slot // block_size, slot % block_size
        for head in range(kv_heads):
            k_val = (key_src[token, head].float() * k_scale).to(key_exp.dtype)
            v_val = (value_src[token, head].float() * v_scale).to(value_exp.dtype)
            if case["flash"]:
                key_exp[block, offset, head] = k_val
                value_exp[block, offset, head] = v_val
            else:
                x_size = case["x_size"]
                key_exp[block, head, :, offset, :] = k_val.view(dim // x_size, x_size)
                if case["shuffle"]:
                    value_exp[block, head, offset // x_size, :, offset % x_size] = v_val
                else:
                    value_exp[block, head, :, offset] = v_val
    return key_exp, value_exp


def _run(
    case,
    *,
    k_scale=None,
    v_scale=None,
    apply_scale=True,
    offs=None,
    zeros=True,
    swa_slot_mapping=None,
):
    k_tensor = (
        torch.tensor([k_scale], device=DEVICE, dtype=torch.float32)
        if k_scale is not None
        else None
    )
    v_tensor = (
        torch.tensor([v_scale], device=DEVICE, dtype=torch.float32)
        if v_scale is not None
        else None
    )
    return fused_qk_rope_reshape_and_cache(
        q=case["q"],
        k=case["k"],
        v=case["v"],
        key_cache=case["key_cache"],
        value_cache=case["value_cache"],
        slot_mapping=case["slot_mapping"],
        pos=case["pos"],
        cos_sin=case["cos_sin"],
        k_scale=k_tensor,
        v_scale=v_tensor,
        is_neox=case["is_neox"],
        flash_layout=case["flash"],
        apply_scale=apply_scale,
        offs=offs,
        output_zeros=zeros,
        swa_slot_mapping=swa_slot_mapping,
    )


def _check_parity(case, *, k_scale=None, v_scale=None, apply_scale=True, offs=None):
    q_out, k_out, key_cache, value_cache = _run(
        case, k_scale=k_scale, v_scale=v_scale, apply_scale=apply_scale, offs=offs
    )[0:4]
    pos = case["pos"] + offs if offs is not None else case["pos"]
    scale_k = 1.0 if (k_scale is None or not apply_scale) else 1.0 / k_scale
    scale_v = 1.0 if (v_scale is None or not apply_scale) else 1.0 / v_scale

    q_ref = _rope_reference(case["q"].float(), pos, case["cos_sin"], case["is_neox"])
    torch.testing.assert_close(
        q_out, q_ref.reshape(q_out.shape).to(q_out.dtype), atol=1e-2, rtol=2e-2
    )

    k_ref = _rope_reference(case["k"].float(), pos, case["cos_sin"], case["is_neox"])
    written = case["slot_mapping"] >= 0
    torch.testing.assert_close(
        k_out[written], k_ref.to(k_out.dtype)[written], atol=1e-2, rtol=2e-2
    )

    key_exp, value_exp = _expected_cache(
        case, k_ref, case["v"].float(), scale_k, scale_v
    )
    for got, expected in ((key_cache, key_exp), (value_cache, value_exp)):
        diff = (got.float() - expected.float()).abs()
        tol = _cache_ulp(got.dtype, expected)
        assert (diff <= tol).all(), (
            f"cache differs by more than one {got.dtype} step: "
            f"max diff {diff.max().item():.6f}"
        )


@pytest.mark.parametrize(
    "dim,q_heads,kv_heads", [(128, 8, 1), (64, 4, 1), (256, 16, 2)]
)
@pytest.mark.parametrize("is_neox,reuse", [(True, True), (True, False), (False, True)])
def test_rope_matches_reference(dim, q_heads, kv_heads, is_neox, reuse):
    case = _make_case(
        dim=dim, q_heads=q_heads, kv_heads=kv_heads, is_neox=is_neox, reuse=reuse
    )
    _check_parity(case)


@pytest.mark.parametrize(
    "flash,shuffle,x_size",
    [
        (True, False, 8),
        (False, False, 8),
        (False, False, 4),
        (False, True, 8),
        (False, True, 16),
    ],
)
def test_cache_layouts(flash, shuffle, x_size):
    case = _make_case(flash=flash, shuffle=shuffle, x_size=x_size, cache_dtype=FP8)
    _check_parity(case)


@pytest.mark.parametrize(
    "q_dtype,cache_dtype",
    [
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.float16),
        (torch.bfloat16, FP8),
    ],
)
def test_cache_dtypes(q_dtype, cache_dtype):
    case = _make_case(q_dtype=q_dtype, cache_dtype=cache_dtype)
    _check_parity(case)


def test_cache_scales():
    case = _make_case()
    _check_parity(case, k_scale=0.02, v_scale=0.03)


def test_cache_scales_skipped_when_apply_scale_is_false():
    case = _make_case()
    _check_parity(case, k_scale=0.02, v_scale=0.03, apply_scale=False)


def test_position_offsets():
    case = _make_case()
    case["pos"] = torch.randint(
        0, 8, (case["pos"].numel(),), device=DEVICE, dtype=torch.int64
    )
    offs = torch.randint(0, 8, (case["pos"].numel(),), device=DEVICE, dtype=torch.int64)
    _check_parity(case, offs=offs)


def test_zeros_output_matches_q_shape():
    case = _make_case()
    zeros_out = _run(case)[4]
    assert zeros_out.shape == case["q"].shape
    assert zeros_out.dtype == case["q"].dtype
    assert torch.count_nonzero(zeros_out) == 0


def test_padding_rows_are_not_written():
    case = _make_case(tokens=4)
    case["slot_mapping"] = torch.tensor([0, 1, -1, 2], device=DEVICE, dtype=torch.int64)
    _check_parity(case)


def test_padding_row_does_not_leak_through_the_swa_map():
    """A -1 row must be dropped before the SWA indirection, not after it."""
    case = _make_case(tokens=4, blocks=16)
    case["slot_mapping"] = torch.tensor([0, 1, -1, 2], device=DEVICE, dtype=torch.int64)
    blocks, block_size = case["key_cache"].shape[0], case["block_size"]
    # swa is a view whose element before the start is a valid slot id: indexing
    # the map with the -1 padding row would land on exactly that slot.
    buffer = torch.cat(
        [
            torch.tensor([200], device=DEVICE),
            torch.arange(blocks * block_size, device=DEVICE),
        ]
    ).to(torch.int64)
    _run(case, swa_slot_mapping=buffer[1:])
    leaked = case["key_cache"][200 // block_size, 200 % block_size]
    assert torch.count_nonzero(leaked) == 0, (
        "the -1 padding row was resolved through slot_mapping_swa and wrote slot 200"
    )


def test_short_slot_mapping_does_not_touch_the_cache():
    """t_slot < t: tokens without a row must not read or write the KV cache."""
    case = _make_case(tokens=8, blocks=16)
    blocks, block_size = case["key_cache"].shape[0], case["block_size"]
    # Slots 100..103 sit behind the view passed as slot_mapping, i.e. they are
    # exactly what a past-the-end load would pick up.
    buffer = torch.tensor(
        [0, 1, 2, 3, 100, 101, 102, 103], device=DEVICE, dtype=torch.int64
    )
    case["slot_mapping"] = buffer[:4]
    _run(case)

    written = [
        block * block_size + offset
        for block in range(blocks)
        for offset in range(block_size)
        if torch.count_nonzero(case["key_cache"][block, offset]) > 0
    ]
    assert sorted(written) == [
        0,
        1,
        2,
        3,
    ], f"tokens past the end of slot_mapping wrote the KV cache: {sorted(written)}"


def test_slot_mapping_longer_than_tokens_is_rejected():
    case = _make_case(tokens=4)
    case["slot_mapping"] = torch.arange(8, device=DEVICE, dtype=torch.int64)
    with pytest.raises(AssertionError):
        _run(case)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
