from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.model_config import is_q8_raw_fp8_nope_layout
from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
    DeepseekSparseAttnBackendKPoolMixin,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _build_cp_local_kv_indices,
    _build_cp_local_kv_spans,
    _prepare_cp_cold_ragged_kv_bf16,
    _validate_flashmla_sparse_q8_backend,
)
from sglang.srt.layers.cp.interleave import interleave_rows_per_request
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

RAGGED = TopkTransformMethod.RAGGED
PAGED = TopkTransformMethod.PAGED


def test_q8_validator_rejects_hisparse():
    """Used to surface only once a batch of the wrong shape was formed, as an
    UnboundLocalError hours into serving; the launch flag is visible at
    construction."""
    kwargs = dict(
        prefill_impl="flashmla_sparse_q8",
        decode_impl="tilelang",
        kv_cache_dtype=torch.bfloat16,
        kv_cache_store_fp8=False,
        qk_rope_head_dim=0,
        device_sm_major=9,
        kv_lora_rank=512,
        hisparse_enabled=True,
    )
    with pytest.raises(ValueError):
        _validate_flashmla_sparse_q8_backend(**kwargs)


def test_q8_validator_rejects_an_unpacked_fp8_pool_with_rope():
    """An fp8 dtype whose pool is not stored packed stays in the raw 576-dim
    layout that the bf16 prefix gather cannot read; it previously surfaced as a
    message-less assert on the first prefix extend."""
    with pytest.raises(ValueError):
        _validate_flashmla_sparse_q8_backend(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="tilelang",
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_store_fp8=False,
            qk_rope_head_dim=64,
            device_sm_major=9,
            kv_lora_rank=512,
        )


@pytest.mark.parametrize(
    "rank,rope,decode,expected",
    [
        (512, 0, "tilelang", True),
        (256, 0, "tilelang", False),
        (512, 64, "tilelang", False),
        (512, 0, "trtllm", False),
        (512, 0, "flashmla_kv", False),
    ],
)
def test_q8_raw_fp8_layout_and_validator_agree(rank, rope, decode, expected):
    assert (
        is_q8_raw_fp8_nope_layout(
            prefill_backend="flashmla_sparse_q8",
            decode_backend=decode,
            kv_lora_rank=rank,
            qk_rope_head_dim=rope,
        )
        is expected
    )
    kwargs = dict(
        prefill_impl="flashmla_sparse_q8",
        decode_impl=decode,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_store_fp8=False,
        kv_lora_rank=rank,
        qk_rope_head_dim=rope,
        device_sm_major=9,
    )
    if expected:
        _validate_flashmla_sparse_q8_backend(**kwargs)
    else:
        with pytest.raises(ValueError, match="unsupported unpacked pool"):
            _validate_flashmla_sparse_q8_backend(**kwargs)


@pytest.mark.parametrize(
    "rank,rope,expected_dim", [(512, 0, 512), (512, 64, 656), (256, 0, 264)]
)
def test_q8_raw_fp8_pool_allocation_matches_layout_guard(rank, rope, expected_dim):
    from sglang.srt.mem_cache.kv_cache_configurator import (
        sizing_helpers as configurator,
    )

    model = SimpleNamespace(
        hf_config=SimpleNamespace(), kv_lora_rank=rank, qk_rope_head_dim=rope
    )
    execution = SimpleNamespace(
        kernel=SimpleNamespace(
            dsa_prefill_backend="flashmla_sparse_q8", dsa_decode_backend="tilelang"
        )
    )
    with (
        patch.object(configurator, "is_deepseek_dsa", return_value=True),
        patch.object(configurator, "_is_hip", False),
        patch.object(configurator, "get_exec", return_value=execution),
        patch.object(
            configurator,
            "get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="null"),
        ),
    ):
        assert (
            configurator.calculate_mla_kv_cache_dim(
                model_config=model, kv_cache_dtype=torch.float8_e4m3fn
            )
            == expected_dim
        )


def _make_padder():
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
    backend._q8kv8_topk_pad_buf = None
    backend._q8kv8_topk_pad_width = None
    return backend


def test_pad_topk_width_pads_kpool_width_with_minus_one():
    indices = torch.arange(2 * 2051, dtype=torch.int32).view(2, 2051)
    padded = _make_padder()._pad_topk_width_buffered(indices, multiple=128)
    assert padded.shape == (2, 2176) and padded.is_contiguous()
    assert torch.equal(padded[:, :2051], indices)
    assert (padded[:, 2051:] == -1).all()


def test_pad_topk_width_reuses_the_buffer_without_leaking_stale_ids():
    """The pad columns are -1-filled once at allocation and never rewritten, so a
    later call with fewer rows must still read -1 there rather than ids left by
    an earlier, larger call."""
    padder = _make_padder()
    first = padder._pad_topk_width_buffered(
        torch.full((4, 2051), 7, dtype=torch.int32), multiple=128
    )
    assert (first[:, 2051:] == -1).all()
    buf = padder._q8kv8_topk_pad_buf
    second = padder._pad_topk_width_buffered(
        torch.full((2, 2051), 9, dtype=torch.int32), multiple=128
    )
    assert padder._q8kv8_topk_pad_buf is buf, "fewer rows must not reallocate"
    assert (second[:, :2051] == 9).all()
    assert (second[:, 2051:] == -1).all()


def test_pad_topk_width_does_not_share_a_buffer_across_different_real_widths():
    """Two different real widths can pad to the same total: 2051 and 2100 both
    round to 2176 at multiple=128. Reusing the buffer across them would leave the
    wider call's real ids in columns the narrower call must read as padding, and
    the SM90 kernel's -1 clamp would consume them as genuine top-k indices."""
    padder = _make_padder()
    wide = padder._pad_topk_width_buffered(
        torch.arange(1, 2100 + 1, dtype=torch.int32).unsqueeze(0), multiple=128
    )
    assert wide.shape == (1, 2176)
    narrow = padder._pad_topk_width_buffered(
        torch.full((1, 2051), 7, dtype=torch.int32), multiple=128
    )
    assert narrow.shape == (1, 2176)
    assert (narrow[:, :2051] == 7).all()
    assert (narrow[:, 2051:] == -1).all(), (
        "stale ids from the wider call leaked into the pad band"
    )


def test_kpool_tail_guard_still_rejects_q8_over_a_packed_fp8_pool():
    """Gathering packed fp8 rows through kpool tail columns is untested, so the
    guard must stay in force there even though q8 prefill is admitted on bf16."""
    backend = SimpleNamespace(
        dsa_index_kpool=4, device_sm_major=9, dsa_kv_cache_store_fp8=True
    )
    indices = torch.full((2, 2051), -1, dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
            backend, indices, "flashmla_sparse_q8", "prefill"
        )


def test_cp_cold_ragged_kv_spans_match_interleave_rank_ownership():
    """Cold interleave CP ranks with a proper bs_idx subset must map their
    compacted RAGGED KV indices to the exact global fresh-KV row spans owned by
    that rank, merging adjacent requests into a single zero-copy span."""
    # Full batch on every rank -> None (no compaction needed).
    assert _build_cp_local_kv_spans([2, 2], [0, 1]) is None

    for cp_size, extend_lens in (
        (2, [1, 1, 3]),
        (8, [1, 9]),
        (8, [1, 2, 3, 4]),
    ):
        starts = [sum(extend_lens[:i]) for i in range(len(extend_lens))]
        for rank in range(cp_size):
            counts = interleave_rows_per_request(extend_lens, rank, cp_size)
            bs_idx = [i for i, c in enumerate(counts) if c > 0]
            spans = _build_cp_local_kv_spans(extend_lens, bs_idx)
            expected_rows = [
                r for i in bs_idx for r in range(starts[i], starts[i] + extend_lens[i])
            ]
            if len(bs_idx) == len(extend_lens):
                assert spans is None
            else:
                assert spans is not None
                actual_rows = [r for s, e in spans for r in range(s, e)]
                assert actual_rows == expected_rows
                # Adjacent owned requests must be merged into one span.
                assert all(spans[j][1] < spans[j + 1][0] for j in range(len(spans) - 1))


@pytest.mark.parametrize("rope_dim", [4, 0])
@pytest.mark.parametrize(
    "bs_idx,expected_rows,expect_single_span",
    [
        ([0, 2], [0, 2, 3, 4], False),  # gapped subset (rank 0 on CP=2 [1,1,3])
        ([1, 2], [1, 2, 3, 4], True),  # contiguous subset (rank 1 on CP=2 [1,1,3])
    ],
)
def test_prepare_cp_cold_ragged_kv_bf16_handles_strided_latent_and_bcg_pad(
    rope_dim, bs_idx, expected_rows, expect_single_span
):
    """Matches interleave.py's strided full_latent[..., :nope]/[..., nope:]
    views (with trailing BCG bucket pad rows) for both RoPE and NoPE."""
    nope = 8
    # 5 live tokens ([1, 1, 3]) + 3 trailing BCG bucket pad rows.
    full_latent = torch.arange(8 * (nope + rope_dim), dtype=torch.bfloat16).view(
        8, nope + rope_dim
    )
    k = full_latent[..., :nope].unsqueeze(1)
    k_rope = full_latent[..., nope:].unsqueeze(1)

    spans = _build_cp_local_kv_spans([1, 1, 3], bs_idx)
    assert spans is not None and (len(spans) == 1) is expect_single_span

    if expect_single_span:
        s, e = spans[0]
        # Verify the zero-copy single-span slice satisfies concat_cast_kv_fp8_pad's
        # view(num_tokens, dim) + stride(-1) == 1 contract on strided views.
        k_view = k[s:e].view(e - s, nope)
        kr_view = k_rope[s:e].view(e - s, rope_dim)
        assert k_view.stride(-1) == 1 and (rope_dim == 0 or kr_view.stride(-1) == 1)
        assert k[s:e].data_ptr() == k.data_ptr() + s * k.stride(0) * k.element_size()

    indices = _build_cp_local_kv_indices(spans, k.device) if len(spans) > 1 else None
    packed = _prepare_cp_cold_ragged_kv_bf16(k, k_rope, spans, indices)
    assert packed.shape == (len(expected_rows), 1, nope + rope_dim)
    assert torch.equal(packed, full_latent[expected_rows].unsqueeze(1))

    # Also verify many discrete spans (256 single-token cold requests on CP=2 -> 128 spans).
    if rope_dim == 4 and not expect_single_span:
        many_lens = [1] * 256
        many_bs_idx = list(range(0, 256, 2))
        many_spans = _build_cp_local_kv_spans(many_lens, many_bs_idx)
        assert many_spans is not None and len(many_spans) == 128
        many_latent = torch.arange(256 * (nope + rope_dim), dtype=torch.bfloat16).view(
            256, nope + rope_dim
        )
        many_idx = _build_cp_local_kv_indices(many_spans, many_latent.device)
        many_packed = _prepare_cp_cold_ragged_kv_bf16(
            many_latent[..., :nope].unsqueeze(1),
            many_latent[..., nope:].unsqueeze(1),
            many_spans,
            many_idx,
        )
        assert torch.equal(many_packed, many_latent[many_bs_idx].unsqueeze(1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
