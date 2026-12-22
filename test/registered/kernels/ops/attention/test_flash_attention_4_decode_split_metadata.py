"""Split-KV decode without per-sequence split metadata.

The FA4 wrapper passes upstream's disable_scheduler_metadata for decode calls that
the SwapAB decode kernel cannot serve (an FP8 KV cache, or the standard backend
forced by FLASH_ATTENTION_SM100_BACKEND). The switch must not reach any other
call, because it also rules SwapAB out, and the result must stay correct when
the requests of a batch have different lengths.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires an SM100-family GPU",
)

PAGE_SIZE, HEADS, KV_HEADS, HEAD_DIM = 128, 32, 8, 128
LENGTHS = (4096, 1500, 300, 129, 2047, 64, 1024, 3000)
FP8_SCALE = 4.0


# One query row per request over a paged KV cache with mixed lengths.
def _decode_inputs(fp8):
    torch.manual_seed(0)
    device, batch = "cuda", len(LENGTHS)
    pages = -(-max(LENGTHS) // PAGE_SIZE)
    q = torch.randn(batch, HEADS, HEAD_DIM, device=device)
    k = torch.randn(batch * pages, PAGE_SIZE, KV_HEADS, HEAD_DIM, device=device)
    v = torch.randn_like(k)
    kwargs = {}
    if fp8:
        q, k, v = ((t * FP8_SCALE).to(torch.float8_e4m3fn) for t in (q, k, v))
        descale = torch.full((batch, KV_HEADS), 1 / FP8_SCALE, device=device)
        kwargs = dict(q_descale=descale, k_descale=descale, v_descale=descale)
    else:
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    kwargs.update(
        cache_seqlens=torch.tensor(LENGTHS, device=device, dtype=torch.int32),
        page_table=torch.arange(batch * pages, device=device, dtype=torch.int32).view(
            batch, pages
        ),
        cu_seqlens_q=torch.arange(batch + 1, device=device, dtype=torch.int32),
        max_seqlen_q=1,
        causal=True,
        softmax_scale=HEAD_DIM**-0.5,
    )
    return q, k, v, kwargs


# FP32 attention on the values the kernel sees.
def _reference(q, k, v, fp8):
    scale = 1 / FP8_SCALE if fp8 else 1.0
    pages = k.shape[0] // len(LENGTHS)
    outs = []
    for i, length in enumerate(LENGTHS):
        ki = k[i * pages : (i + 1) * pages].float().flatten(0, 1)[:length] * scale
        vi = v[i * pages : (i + 1) * pages].float().flatten(0, 1)[:length] * scale
        qi = q[i].float() * scale
        ki = ki.repeat_interleave(HEADS // KV_HEADS, dim=1)
        vi = vi.repeat_interleave(HEADS // KV_HEADS, dim=1)
        p = torch.softmax(torch.einsum("hd,khd->hk", qi, ki) * HEAD_DIM**-0.5, -1)
        outs.append(torch.einsum("hk,khd->hd", p, vi))
    return torch.stack(outs)


@pytest.fixture
def forward_switch(monkeypatch):
    """Records disable_scheduler_metadata of every forward call of the wrapper."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper

    seen, forward = [], wrapper._flash_attn_varlen_func

    def spy(*args, **kwargs):
        seen.append(kwargs.get("disable_scheduler_metadata", False))
        return forward(*args, **kwargs)

    monkeypatch.setattr(wrapper, "_flash_attn_varlen_func", spy)
    return seen


@pytest.mark.parametrize(
    "fp8, backend, num_splits, expected",
    [
        (True, None, 0, True),  # FP8 KV cache: SwapAB cannot run
        (True, None, 1, False),  # one split has no split metadata
        (False, None, 0, False),  # BF16 decode keeps SwapAB
        (False, "standard", 0, True),  # SwapAB switched off by the user
        (False, "standard", 1, False),
    ],
)
def test_switch_reaches_only_split_decode_without_swapab(
    forward_switch, monkeypatch, fp8, backend, num_splits, expected
):
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        flash_attn_with_kvcache,
    )

    if backend is None:
        monkeypatch.delenv("FLASH_ATTENTION_SM100_BACKEND", raising=False)
    else:
        monkeypatch.setenv("FLASH_ATTENTION_SM100_BACKEND", backend)
    q, k, v, kwargs = _decode_inputs(fp8)
    out = flash_attn_with_kvcache(q, k, v, num_splits=num_splits, **kwargs)
    assert forward_switch == [expected]
    error = (out.float() - _reference(q, k, v, fp8)).abs().max().item()
    assert error < 2e-2, error


def test_switch_does_not_reach_prefill_or_batch_invariant_mode(
    forward_switch, monkeypatch
):
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        flash_attn_with_kvcache,
    )
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    monkeypatch.setenv("FLASH_ATTENTION_SM100_BACKEND", "standard")
    q, k, v, kwargs = _decode_inputs(fp8=False)
    # Two query rows per request: a prefill-shaped call.
    rows = torch.arange(0, 2 * len(LENGTHS) + 1, 2, device=q.device, dtype=torch.int32)
    prefill = dict(kwargs, cu_seqlens_q=rows, max_seqlen_q=2)
    flash_attn_with_kvcache(q.repeat_interleave(2, 0), k, v, num_splits=0, **prefill)
    previous = batch_invariance.is_batch_invariant()
    batch_invariance.set_batch_invariant(True)
    try:
        flash_attn_with_kvcache(q, k, v, num_splits=0, **kwargs)
    finally:
        batch_invariance.set_batch_invariant(previous)
    assert forward_switch == [False, False]


@pytest.mark.parametrize(
    "fp8, out_dtype, writes_in_place",
    [
        (True, torch.bfloat16, True),  # FP8 Q/K/V: the kernel's own output dtype
        (False, torch.float32, False),  # cast into out after the kernel
    ],
)
def test_out_is_written_in_place_when_it_has_the_kernel_dtype(
    monkeypatch, fp8, out_dtype, writes_in_place
):
    """BUG REGRESSION. With FP8 Q/K/V and a BF16 out, the wrapper dropped out and the
    kernel wrote a new buffer that was then copied into out, on every layer."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper

    passed, forward = [], wrapper._flash_attn_varlen_func

    def spy(*args, **kwargs):
        passed.append(kwargs.get("out") is not None)
        return forward(*args, **kwargs)

    monkeypatch.setattr(wrapper, "_flash_attn_varlen_func", spy)
    q, k, v, kwargs = _decode_inputs(fp8)
    out = torch.full(q.shape, float("nan"), device=q.device, dtype=out_dtype)
    result = wrapper.flash_attn_with_kvcache(q, k, v, out=out, **kwargs)
    assert passed == [writes_in_place]
    assert result.data_ptr() == out.data_ptr()
    error = (out.float() - _reference(q, k, v, fp8)).abs().max().item()
    assert error < 2e-2, error


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
