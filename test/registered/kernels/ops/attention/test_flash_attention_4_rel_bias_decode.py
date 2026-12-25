"""Relative-bias decode on SM100 / SM103 with pack_gqa left to FA4.

For one query row per sequence the FA4 wrapper replaces the callers' pack_gqa=False
with None. FA4 then runs the SwapAB kernel where it accepts the call, and otherwise
the standard kernel, which it may run with packed GQA. Each route must match the
pinned route and an FP32 reference; prefill-shaped calls and batch-invariant mode
keep the pin.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires an SM100-family GPU",
)

# A GQA group of 6 does not divide 128: the group size the pin was for.
PAGE_SIZE, HEADS, KV_HEADS, HEAD_DIM = 128, 48, 8, 128
LENGTHS = (4096, 1500, 300, 129, 2047, 64, 1024, 3000)


# rows_per_request query rows per request over a shuffled paged KV cache.
def _decode_inputs(rel_extent, rows_per_request=1):
    torch.manual_seed(0)
    device, batch = "cuda", len(LENGTHS)
    pages = -(-max(LENGTHS) // PAGE_SIZE)
    total_q = batch * rows_per_request
    q = torch.randn(total_q, HEADS, HEAD_DIM, device=device).bfloat16()
    k = torch.randn(batch * pages, PAGE_SIZE, KV_HEADS, HEAD_DIM, device=device)
    k = k.bfloat16()
    v = torch.randn_like(k)
    page_table = torch.randperm(batch * pages, device=device, dtype=torch.int32)
    rel_bias = torch.randn(total_q, HEADS, rel_extent, device=device).bfloat16()
    kwargs = dict(
        cache_seqlens=torch.tensor(LENGTHS, device=device, dtype=torch.int32),
        page_table=page_table.view(batch, pages),
        cu_seqlens_q=torch.arange(
            0, total_q + 1, rows_per_request, device=device, dtype=torch.int32
        ),
        max_seqlen_q=rows_per_request,
        causal=True,
        softmax_scale=HEAD_DIM**-0.5,
        num_splits=1,
        rel_bias=rel_bias,
    )
    return q, k, v, kwargs


# FP32 decode attention with the banded relative bias added to the scaled scores.
def _reference(q, k, v, kwargs, window_left):
    rel_bias, page_table = kwargs["rel_bias"].float(), kwargs["page_table"]
    extent = rel_bias.shape[-1]
    outs, lses = [], []
    for i, length in enumerate(LENGTHS):
        ki = k[page_table[i].long()].float().flatten(0, 1)[:length]
        vi = v[page_table[i].long()].float().flatten(0, 1)[:length]
        ki = ki.repeat_interleave(HEADS // KV_HEADS, dim=1)
        vi = vi.repeat_interleave(HEADS // KV_HEADS, dim=1)
        scores = torch.einsum("hd,khd->hk", q[i].float(), ki) * HEAD_DIM**-0.5
        rel = (length - 1) - torch.arange(length, device=q.device)
        in_band = rel < extent
        bias = rel_bias[i][:, rel.clamp(max=extent - 1)]
        scores = scores + torch.where(in_band, bias, 0.0)
        if window_left is not None:
            scores = scores.masked_fill(rel > window_left, -torch.inf)
        lses.append(torch.logsumexp(scores, -1))
        outs.append(torch.einsum("hk,khd->hd", torch.softmax(scores, -1), vi))
    return torch.stack(outs), torch.stack(lses)


@pytest.fixture
def routes(monkeypatch):
    """Records (pack_gqa passed to FA4, SwapAB chosen) for every forward call."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper
    from sglang.kernels.ops.attention.flash_attn.cute import interface

    seen, forward, get_config = (
        [],
        wrapper._flash_attn_varlen_func,
        interface._get_fwd_config,
    )

    def forward_spy(*args, **kwargs):
        seen.append([kwargs.get("pack_gqa")])
        return forward(*args, **kwargs)

    def config_spy(*args, **kwargs):
        config, inputs = get_config(*args, **kwargs)
        seen[-1].append(config.use_swapab)
        return config, inputs

    monkeypatch.setattr(wrapper, "_flash_attn_varlen_func", forward_spy)
    monkeypatch.setattr(interface, "_get_fwd_config", config_spy)
    return seen


def _call(q, k, v, kwargs, window_left):
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        flash_attn_with_kvcache,
    )

    # As the Inkling2 layers call it: FP32 output, LSE returned, pack_gqa pinned.
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    return flash_attn_with_kvcache(
        q,
        k,
        v,
        window_size=(window_left, 0) if window_left is not None else (-1, -1),
        pack_gqa=False,
        return_softmax_lse=True,
        out=out,
        **kwargs,
    )


@pytest.mark.parametrize(
    "rel_extent, window_left", [(1024, None), (512, 511)], ids=["global", "local"]
)
def test_rel_bias_decode_runs_swapab(routes, monkeypatch, rel_extent, window_left):
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper

    monkeypatch.delenv("FLASH_ATTENTION_SM100_BACKEND", raising=False)
    q, k, v, kwargs = _decode_inputs(rel_extent)
    out, lse = _call(q, k, v, kwargs, window_left)
    out, lse = out.clone(), lse.clone()
    assert routes == [[None, True]]

    # The pinned route: the standard kernel on a 128-row tile with one real row.
    monkeypatch.setattr(wrapper, "_rel_bias_decode_packs", lambda **_: False)
    pinned_out, pinned_lse = _call(q, k, v, kwargs, window_left)
    assert routes[1] == [False, False]

    # Both routes write a BF16 result that the wrapper casts to the FP32 out.
    assert (out - pinned_out).abs().max().item() <= 2**-7
    assert (lse - pinned_lse).abs().max().item() <= 1e-3
    ref_out, ref_lse = _reference(q, k, v, kwargs, window_left)
    assert (out - ref_out).abs().max().item() < 2e-2
    # The varlen LSE is (heads, total_q).
    assert (lse - ref_lse.T).abs().max().item() < 1e-2


def test_rel_bias_decode_standard_backend_packs(routes, monkeypatch):
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper
    from sglang.kernels.ops.attention.flash_attn.cute import interface

    # SwapAB ruled out: FA4 runs the standard kernel and chooses the packing itself.
    monkeypatch.setenv("FLASH_ATTENTION_SM100_BACKEND", "standard")
    packed, get_config = [], interface._get_fwd_config

    def config_spy(*args, **kwargs):
        config, inputs = get_config(*args, **kwargs)
        packed.append(config.pack_gqa)
        return config, inputs

    monkeypatch.setattr(interface, "_get_fwd_config", config_spy)
    q, k, v, kwargs = _decode_inputs(1024)
    out, lse = _call(q, k, v, kwargs, None)
    out, lse = out.clone(), lse.clone()
    monkeypatch.setattr(wrapper, "_rel_bias_decode_packs", lambda **_: False)
    pinned_out, pinned_lse = _call(q, k, v, kwargs, None)
    assert routes == [[None, False], [False, False]]
    assert packed == [True, False]

    # Packing only changes which query heads share a tile, not the order of any sum.
    assert torch.equal(out, pinned_out)
    assert torch.equal(lse, pinned_lse)
    ref_out, ref_lse = _reference(q, k, v, kwargs, None)
    assert (out - ref_out).abs().max().item() < 2e-2
    assert (lse - ref_lse.T).abs().max().item() < 1e-2


def test_prefill_and_batch_invariant_mode_keep_the_pin(routes, monkeypatch):
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    monkeypatch.delenv("FLASH_ATTENTION_SM100_BACKEND", raising=False)
    # Extent 1000 keeps the two-row call off the frozen copy (it needs a multiple of 128).
    q, k, v, kwargs = _decode_inputs(1000, rows_per_request=2)
    _call(q, k, v, kwargs, None)
    q, k, v, kwargs = _decode_inputs(1024)
    previous = batch_invariance.is_batch_invariant()
    batch_invariance.set_batch_invariant(True)
    try:
        _call(q, k, v, kwargs, None)
    finally:
        batch_invariance.set_batch_invariant(previous)
    assert routes == [[False, False], [False, False]]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
