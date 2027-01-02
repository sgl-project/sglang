from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.configs.model_config import is_q8_raw_fp8_nope_layout
from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
    DeepseekSparseAttnBackendKPoolMixin,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _validate_flashmla_sparse_q8_backend,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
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


@pytest.mark.parametrize(
    "enabled, phase, logit_cap, admitted",
    [
        (True, "prefill", 0.0, True),
        # OPUS applies no cap, and the per-token aiter path cannot take the tail
        (True, "prefill", 5.0, False),
        (True, "decode", 0.0, False),
        (False, "prefill", 0.0, False),
    ],
)
def test_kpool_tail_guard_admits_exactly_the_calls_dispatched_to_aiter_sparse_prefill(
    enabled, phase, logit_cap, admitted
):
    backend = SimpleNamespace(
        dsa_index_kpool=4,
        device_sm_major=9,
        dsa_kv_cache_store_fp8=False,
        aiter_sparse_prefill=enabled,
    )
    layer = SimpleNamespace(logit_cap=logit_cap)
    # 2,048 top-k columns and 3 kpool tail columns
    indices = torch.full((2, 2051), -1, dtype=torch.int32)

    uses_opus = DeepseekSparseAttnBackend._uses_aiter_sparse_prefill(
        backend, "aiter", phase, layer
    )
    assert uses_opus is admitted

    check = DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend
    if admitted:
        check(backend, indices, "aiter", phase, aiter_sparse_prefill=uses_opus)
    else:
        with pytest.raises(NotImplementedError):
            check(backend, indices, "aiter", phase, aiter_sparse_prefill=uses_opus)


# GLM-5.3-Flash on gfx950: every term of the gate holds.
_OPUS_POOL = dict(
    is_hip=True,
    is_gfx95=True,
    sink_free_opus=True,
    prefill_impl="aiter",
    kv_cache_dtype=torch.bfloat16,
    kv_cache_store_fp8=False,
    qk_rope_head_dim=0,
    kv_lora_rank=512,
    attn_dcp_size=1,
    shards_index_k=False,
    hisparse_coordinator=None,
)

_ONE_FAILING_TERM = {
    "cuda": dict(is_hip=False),
    "not gfx950": dict(is_gfx95=False),
    "no sink-free OPUS entry": dict(sink_free_opus=False),
    "triton prefill": dict(prefill_impl="triton"),
    "fp8 pool dtype": dict(kv_cache_dtype=torch.float8_e4m3fn),
    "fp8 store": dict(kv_cache_store_fp8=True),
    "rope": dict(qk_rope_head_dim=64),
    "kv_lora_rank 256": dict(kv_lora_rank=256),
    "dcp": dict(attn_dcp_size=2),
    "sharded index k": dict(shards_index_k=True),
    "hisparse": dict(hisparse_coordinator=object()),
}


@pytest.mark.parametrize(
    "failing_term",
    [{}, *_ONE_FAILING_TERM.values()],
    ids=["every term holds", *_ONE_FAILING_TERM],
)
def test_aiter_sparse_prefill_needs_every_term_of_the_gate(failing_term):
    gate = {**_OPUS_POOL, **failing_term}
    with (
        patch.object(dsa_backend, "_is_hip", gate.pop("is_hip")),
        patch.object(dsa_backend, "_IS_GFX95", gate.pop("is_gfx95")),
        patch.object(
            dsa_backend,
            "opus_sparse_prefill_without_sink_available",
            return_value=gate.pop("sink_free_opus"),
        ),
    ):
        supported = dsa_backend._aiter_sparse_prefill_supported(**gate)
    assert supported is (not failing_term)


@pytest.mark.parametrize(
    "enabled, logit_cap, uses_opus",
    [(True, 0.0, True), (True, 30.0, False), (False, 0.0, False)],
)
def test_forward_extend_calls_the_opus_kernel_only_when_admitted(
    enabled, logit_cap, uses_opus
):
    rows, heads, rank, pool_rows = 3, 2, 512, 8
    kv_cache = torch.randn(pool_rows, 1, rank)
    pool = SimpleNamespace(
        get_key_buffer=lambda _layer_id: kv_cache,
        start_layer=0,
        layer_transfer_counter=None,
    )
    per_token_output, csr, opus_output = object(), object(), object()
    backend = SimpleNamespace(
        dsa_prefill_impl="aiter",
        aiter_sparse_prefill=enabled,
        kv_lora_rank=rank,
        dsa_index_kpool=1,
        dsa_kv_cache_store_fp8=False,
        dsa_shards_index_k=False,
        use_mha=False,
        use_fused_topk=True,
        dsa_topk_backend=DSATopKBackend.SGL_KERNEL,
        hisparse_coordinator=None,
        forward_metadata=SimpleNamespace(dcp_gathered_prefill=False),
        kv_layers=PlainPoolRouter(pool, IdSpaceKind.FULL),
        _forward_aiter_extend=MagicMock(return_value=per_token_output),
    )
    for name in (
        "_resolve_kpool_tail_backend",
        "_uses_aiter_sparse_prefill",
        "_check_kpool_tail_backend",
        "get_topk_transform_method",
        "_pad_topk_indices",
        "_get_fused_topk_page_table",
    ):
        method = getattr(DeepseekSparseAttnBackend, name)
        setattr(backend, name, MethodType(method, backend))
    layer = SimpleNamespace(
        layer_id=0,
        is_cross_attention=False,
        tp_q_head_num=heads,
        head_dim=rank,
        v_head_dim=rank,
        scaling=0.125,
        logit_cap=logit_cap,
    )
    q = torch.randn(rows, heads, rank)
    topk_indices = torch.tensor(
        [[0, 3, -1, -1], [1, -1, 5, 2], [7, 6, 4, -1]], dtype=torch.int32
    )

    with (
        patch.object(dsa_backend, "combined_to_csr", return_value=csr) as to_csr,
        patch.object(
            dsa_backend, "opus_sparse_prefill", return_value=opus_output
        ) as opus,
    ):
        output = DeepseekSparseAttnBackend.forward_extend(
            backend,
            q,
            None,
            None,
            layer,
            SimpleNamespace(forward_mode=ForwardMode.EXTEND),
            save_kv_cache=False,
            topk_indices=topk_indices,
        )

    if not uses_opus:
        assert output is per_token_output
        to_csr.assert_not_called()
        opus.assert_not_called()
        return
    assert output is opus_output
    backend._forward_aiter_extend.assert_not_called()
    page_table, lens, row_start, row_end = to_csr.call_args.args
    assert torch.equal(page_table, topk_indices)
    assert torch.equal(lens, torch.full((rows,), 4, dtype=torch.int32))
    assert (row_start, row_end) == (0, pool_rows)
    q_nope, kv, csr_arg, attn_sink, sm_scale = opus.call_args.args
    assert torch.equal(q_nope, q)
    assert kv.shape == (pool_rows, rank) and kv.data_ptr() == kv_cache.data_ptr()
    assert (csr_arg, attn_sink, sm_scale) == (csr, None, layer.scaling)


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
