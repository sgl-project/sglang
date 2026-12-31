"""Exactness tests for gfx950 sampled-threshold one-read DSA prefill top-k."""

import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.dsa.sampled_topk_hip import (
    SAMPLED_TOPK_K,
    SAMPLED_TOPK_MIN_KEYS,
    SAMPLED_TOPK_MIN_ROWS,
    can_use_sampled_topk,
    dsa_sampled_topk_transform_ragged_fused,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx95_supported()),
    reason="gfx950 (MI35x) only",
)


def _sampled_topk(scores, lengths, row_starts=None):
    """Positions in each row's window: the ragged transform with zero offsets."""
    return dsa_sampled_topk_transform_ragged_fused(
        scores, lengths, torch.zeros_like(lengths), SAMPLED_TOPK_K, row_starts
    )


def _assert_exact(scores, out, lengths, row_starts=None):
    for row_idx in range(scores.shape[0]):
        start = int(row_starts[row_idx].item()) if row_starts is not None else 0
        length = int(lengths[row_idx].item())
        got = out[row_idx]
        if length <= SAMPLED_TOPK_K:
            expected = torch.arange(length, dtype=torch.int32, device=scores.device)
            assert torch.equal(got[:length], expected)
            assert (got[length:] == -1).all()
            continue
        assert got.min().item() >= 0 and got.max().item() < length
        assert got.unique().numel() == SAMPLED_TOPK_K
        row = scores[row_idx, start : start + length]
        got_vals = row[got.long()].sort(descending=True).values
        ref_vals = torch.topk(row, SAMPLED_TOPK_K).values.sort(descending=True).values
        assert torch.equal(got_vals, ref_vals)


def test_can_use_sampled_topk_thresholds():
    rows, keys = SAMPLED_TOPK_MIN_ROWS, SAMPLED_TOPK_MIN_KEYS
    wide = torch.empty((rows, keys), device="cuda")
    assert can_use_sampled_topk(wide, SAMPLED_TOPK_K, keys)
    assert not can_use_sampled_topk(wide, SAMPLED_TOPK_K, keys - 1)
    assert not can_use_sampled_topk(wide[1:], SAMPLED_TOPK_K, keys)
    assert not can_use_sampled_topk(wide, 1024, keys)
    assert not can_use_sampled_topk(wide.cpu(), SAMPLED_TOPK_K, keys)


def test_sampled_topk_exact_and_fallbacks():
    gen = torch.Generator(device="cuda").manual_seed(77)

    # Realistic sink + local window distribution (hits the 1-read sampled path).
    real = torch.randn(64, 70000, device="cuda", dtype=torch.float32, generator=gen)
    real *= 0.25
    real[:, :256] += 3.0
    real[:, -1024:] += 2.0
    lengths = torch.full((64,), 70000, device="cuda", dtype=torch.int32)
    _assert_exact(real, _sampled_topk(real, lengths), lengths)

    # High scores only on sampled middle lines, which stand for ~8 keys each: the
    # threshold passes just 400 keys (exercises the underflow fallback).
    spike = torch.rand(8, 70000, device="cuda", dtype=torch.float32, generator=gen)
    stride = (70000 - 1024 - 4096 - 16) // 511
    for line in range(100, 125):
        col = 1024 + (line * stride & ~3)
        spike[:, col : col + 16] = 100.0
    spike_lens = torch.full((8,), 70000, device="cuda", dtype=torch.int32)
    _assert_exact(spike, _sampled_topk(spike, spike_lens), spike_lens)

    # All-equal and heavy ties (exercises overflow rescan fallback) + signed zeros.
    ties = torch.full((8, 70000), 3.14159, device="cuda", dtype=torch.float32)
    ties[:4, :500] = 9.0
    ties[4:, :] = 0.0
    ties[4:, 1000:5000] = -0.0
    ties[4:, :1000] = 1.0
    _assert_exact(ties, _sampled_topk(ties, spike_lens), spike_lens)

    # Mixed lengths including <= topk and unaligned row_starts.
    mixed = torch.randn(12, 72000, device="cuda", dtype=torch.float32, generator=gen)
    row_starts = torch.tensor(
        [0, 1, 2, 3, 5, 7, 13, 17, 1, 2, 3, 4], dtype=torch.int32, device="cuda"
    )
    mixed_lens = torch.tensor(
        [0, 500, 2048, 3000, 6143, 6144, 65536, 70000, 1, 2047, 2049, 71900],
        dtype=torch.int32,
        device="cuda",
    )
    _assert_exact(
        mixed,
        _sampled_topk(mixed, mixed_lens, row_starts),
        mixed_lens,
        row_starts=row_starts,
    )


def test_ragged_transform_adds_the_offsets():
    from sgl_kernel import fast_topk_transform_ragged_fused

    gen = torch.Generator(device="cuda").manual_seed(91)
    scores = torch.randn(64, 70000, device="cuda", generator=gen)
    lengths = torch.full((64,), 70000, device="cuda", dtype=torch.int32)
    offsets = torch.arange(64, dtype=torch.int32, device="cuda") * 1000
    got = dsa_sampled_topk_transform_ragged_fused(
        scores, lengths, offsets, SAMPLED_TOPK_K
    )
    ref = fast_topk_transform_ragged_fused(scores, lengths, offsets, SAMPLED_TOPK_K)
    assert torch.equal(got.sort(dim=1).values, ref.sort(dim=1).values)


def test_sampled_topk_nan_signed_zero_and_graph_replay():
    from sgl_kernel import fast_topk_v2

    def order_key_u32(vals: torch.Tensor) -> torch.Tensor:
        bits = vals.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neg = (bits & 0x80000000) != 0
        return torch.where(neg, (~bits) & 0xFFFFFFFF, bits | 0x80000000)

    gen = torch.Generator(device="cuda").manual_seed(123)
    scores = torch.randn(64, 70000, device="cuda", dtype=torch.float32, generator=gen)
    # Inject +NaN, -NaN, +0.0, and -0.0 and compare ordered uint32 keys against sgl_kernel.
    scores[:, 10] = float("nan")
    scores[:, 11] = -float("nan")
    scores[:, 100:2500] = 0.0
    scores[:, 2500:5000] = -0.0
    # Half the rows have 1,000 positive scores, so the cutoff falls within the +0.0 keys.
    scores[32:, 5000:] = -1.0
    scores[32:, :100] = 1.0
    scores[32:, 6000:6900] = 1.0
    lengths = torch.full((64,), 70000, device="cuda", dtype=torch.int32)
    got = _sampled_topk(scores, lengths)
    ref = fast_topk_v2(scores, lengths, SAMPLED_TOPK_K)
    for row_idx in range(64):
        got_keys = order_key_u32(scores[row_idx, got[row_idx].long()]).sort().values
        ref_keys = order_key_u32(scores[row_idx, ref[row_idx].long()]).sort().values
        assert torch.equal(got_keys, ref_keys)

    # CUDA graph capture and replay with updated lengths and row_starts.
    g_scores = torch.randn(64, 72000, device="cuda", dtype=torch.float32, generator=gen)
    g_lengths = torch.full((64,), 66000, device="cuda", dtype=torch.int32)
    g_starts = torch.zeros(64, device="cuda", dtype=torch.int32)
    _ = _sampled_topk(g_scores, g_lengths, g_starts)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = _sampled_topk(g_scores, g_lengths, g_starts)
    g_lengths.fill_(70000)
    g_starts.copy_(torch.arange(64, dtype=torch.int32, device="cuda") * 17)
    graph.replay()
    torch.cuda.synchronize()
    _assert_exact(g_scores, g_out, g_lengths, row_starts=g_starts)


LONG = SAMPLED_TOPK_MIN_KEYS
ROWS = SAMPLED_TOPK_MIN_ROWS


@pytest.mark.parametrize(
    "requests, env, chunks_taken",
    [
        # (cached keys, new rows) of each request
        pytest.param([(LONG, ROWS)], {}, 1, id="one-long-request"),
        pytest.param([(LONG, ROWS), (LONG + 5, ROWS)], {}, 2, id="two-long-requests"),
        # v2 is up to 2.6x faster on short rows, however wide the score matrix is
        pytest.param([(LONG, ROWS), (300, ROWS)], {}, 0, id="a-short-request"),
        pytest.param([(LONG - 2, ROWS)], {}, 0, id="short-first-row"),
        pytest.param([(LONG, ROWS - 1)], {}, 0, id="few-rows"),
        pytest.param([(LONG, ROWS)], {"SGLANG_DSA_FUSE_TOPK": False}, 0, id="opt-out"),
        pytest.param([(LONG, ROWS)], {"SGLANG_TOPK_V2_MODE": 2}, 0, id="same-set"),
    ],
)
def test_prefill_indexer_dispatch(requests, env, chunks_taken):
    """With top-k v2 on, as by default, the chunked ragged prefill takes the sampled
    kernel for long requests only, and returns v2's selection."""
    from sglang.kernels.ops.attention.dsa import sampled_topk_hip
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_hip
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    i32 = dict(device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([cached + new for cached, new in requests])
    extend_lens = [new for _, new in requests]
    rows, keys = sum(extend_lens), int(seq_lens.sum())
    starts = (seq_lens.cumsum(0) - seq_lens).repeat_interleave(
        torch.tensor(extend_lens)
    )
    starts = starts.to(**i32)
    lengths = torch.cat([torch.arange(c + 1, c + n + 1) for c, n in requests])
    lengths = lengths.to(**i32)
    gen = torch.Generator(device="cuda").manual_seed(5)
    # distinct scores, so the selection is unique; v2 takes a stride in multiples of 4
    scores = torch.randperm(-(-keys // 4) * 4, device="cuda", generator=gen).float()
    scores = scores.repeat(rows, 1)

    class Metadata(DSAIndexerMetadata):
        get_logical_page_table = lambda self: torch.zeros(len(requests), 1, **i32)
        get_indexer_kvcache_range = lambda self: (starts, starts + lengths)
        get_indexer_kvcache_start_cpu = lambda self: None
        get_indexer_seq_len = get_indexer_seq_len_cpu = lambda self: seq_lens
        get_seqlens_expanded = lambda self: lengths
        get_token_to_batch_idx = lambda self: None

    metadata = Metadata(
        attn_metadata=SimpleNamespace(topk_indices_offset=starts),
        topk_transform_method=TopkTransformMethod.RAGGED,
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
        seq_lens_cpu=seq_lens,
        extend_seq_lens_cpu=extend_lens,
    )
    pool = SimpleNamespace(
        index_page_size=64,
        get_index_k_scale_buffer=lambda *args: (
            torch.zeros(keys, 1, dtype=torch.uint8, device="cuda"),
            torch.ones(keys, 1, device="cuda"),
        ),
    )
    indexer = SimpleNamespace(
        index_topk=SAMPLED_TOPK_K,
        fp4_index_k=False,
        use_sm120_fused_indexer=False,
        linear_gate=None,
        sampled_prefill_topk=None,
        _filter_topk=False,
        _MQA_LOGITS_BYTES_PER_ELEM=4,
        _indexer_tp_split=lambda **kwargs: None,
        _with_real_sm_count=contextlib.nullcontext,
        _mask_init_and_local_tokens=lambda *args: None,
    )
    # one chunk per request, each of its own rows
    chunk = max(extend_lens)
    indexer._get_mqa_logits_budget_bytes = lambda index: chunk * keys * 4
    q = torch.arange(rows, device="cuda").view(rows, 1, 1)

    def logits(indexer, q, weights, kv, ks, ke, metadata=None, ks_cpu=None):
        return scores[q.flatten()][:, :keys]

    def run():
        return dsa_indexer.Indexer._get_topk_ragged(
            indexer, batch, 0, q, torch.ones(rows, 1, 1, device="cuda"), metadata
        )

    with contextlib.ExitStack() as stack:
        for name, value in env.items():
            stack.enter_context(getattr(envs, name).override(value))
        for target, name, value in (
            (dsa_indexer, "get_token_to_kv_pool", lambda: pool),
            (dsa_indexer, "DSATokenToKVPool", object),
            (dsa_indexer, "dsa_shards_index_k", lambda: False),
            (dsa_indexer, "use_bf16_indexer_logits", lambda: False),
            (dsa_indexer, "_use_aiter_preshuffle", True),
            (
                dsa_indexer,
                "mqa_logits_should_chunk",
                lambda **kwargs: (True, kwargs["get_budget_bytes"]()),
            ),
            (dsa_indexer_hip, "ragged_mqa_logits", logits),
        ):
            stack.enter_context(patch.object(target, name, value, create=True))
        sampled = stack.enter_context(
            patch.object(
                sampled_topk_hip,
                "dsa_sampled_topk_transform_ragged_fused",
                wraps=dsa_sampled_topk_transform_ragged_fused,
            )
        )
        got = run()
        assert len(sampled.call_args_list) == chunks_taken
        with patch.object(dsa_indexer_hip, "sampled_topk_min_keys", lambda *args: 0):
            ref = run()
        assert len(sampled.call_args_list) == chunks_taken
    assert torch.equal(got.sort(dim=1).values, ref.sort(dim=1).values)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
