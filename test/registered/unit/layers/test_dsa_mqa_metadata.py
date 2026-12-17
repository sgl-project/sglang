"""SAIL scheduler ABI and expanded weighted-DSA query-row contracts."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.dsa.sail.mqa_logits import PagedMQAMetadata
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention import dsa_backend as sail_backend
from sglang.srt.layers.attention.dsa import kpool_plan
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


Backend = sail_backend.SailDeepseekSparseAttnBackend


def backend(fp4=False):
    return SimpleNamespace(
        device_capability=(8, 9),
        dsa_index_kpool=1,
        num_q_heads=8,  # Main attention heads must not be used for the indexer.
        num_indexer_heads=32,
        indexer_head_dim=128,
        token_to_kv_pool=SimpleNamespace(use_fp4_indexer=fp4),
        _paged_mqa_schedule_metadata_extra=lambda: (
            1,
            32,
            128,
            torch.int8 if fp4 else torch.float8_e4m3fn,
        ),
    )


@pytest.mark.parametrize("fp4", [False, True])
def test_typed_metadata_and_expanded_rows(fp4):
    b = backend(fp4)
    lens = torch.tensor([[64, 65], [128, 129]], dtype=torch.int32)
    with (
        patch.object(sail_backend, "resolve_paged_mqa_logits_metadata_fn") as resolver,
        patch.object(sail_backend, "resolve_num_sms", return_value=39),
        envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(False),
    ):
        Backend._build_paged_mqa_schedule_metadata(b, lens)
    args, kwargs = resolver.return_value.call_args
    assert args[0].shape == (4, 1)
    torch.testing.assert_close(args[0][:, 0], lens.flatten())
    assert kwargs["metadata_extra"] == (
        1,
        32,
        128,
        torch.int8 if fp4 else torch.float8_e4m3fn,
    )
    if fp4:
        torch.testing.assert_close(
            kwargs["indices"], torch.arange(4, dtype=torch.int32)
        )
    else:
        assert "indices" not in kwargs


def test_indexer_heads_and_dtype():
    with envs.SGLANG_SAIL_BF16_INDEXER.override(False):
        for fp4 in [False, True]:
            assert Backend._paged_mqa_schedule_metadata_extra(backend(fp4)) == (
                1,
                32,
                128,
                torch.int8 if fp4 else torch.float8_e4m3fn,
            )


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_pooled_schedule_uses_resolved_cache_dtype(wrapped, dtype):
    b = backend()
    b.dsa_index_kpool = 4
    pool = SimpleNamespace(index_k_dtype=dtype, use_fp4_indexer=False)
    b.token_to_kv_pool = SimpleNamespace(full_kv_pool=pool) if wrapped else pool
    with envs.SGLANG_SAIL_BF16_INDEXER.override(True):
        assert Backend._paged_mqa_schedule_metadata_extra(b) == (
            1,
            32,
            128,
            dtype,
        )


def test_pool_schedule_default_deep_gemm():
    gemm = SimpleNamespace(
        get_num_sms=lambda: 19,
        get_paged_mqa_logits_metadata=lambda *args: args,
    )
    with (
        patch.object(kpool_plan, "is_cuda", return_value=True),
        patch.object(kpool_plan, "_get_deep_gemm", return_value=gemm),
    ):
        lens, page, sms = kpool_plan._compute_pool_schedule_metadata(
            torch.tensor([0, 4]), index_page_size=128
        )
    assert (page, sms) == (128, 19)
    torch.testing.assert_close(lens, torch.tensor([[1], [4]]))


def _sail_builder(build):
    b = SimpleNamespace(_build_paged_mqa_schedule_metadata=build)
    return Backend._pool_schedule_builder.__get__(b)


def test_pool_schedule_uses_backend_builder():
    seen = []

    def builder(lens):
        seen.append(lens)
        return lens

    with patch.object(kpool_plan, "is_cuda", return_value=True):
        actual = kpool_plan._compute_pool_schedule_metadata(
            torch.tensor([0, 4]),
            index_page_size=64,
            schedule_builder=_sail_builder(builder),
        )
    assert actual is seen[0]
    torch.testing.assert_close(actual, torch.tensor([[1], [4]]))


def _schedule_target(kind, rows=4):
    if kind == "raw":
        return torch.zeros((rows, 1), dtype=torch.int32)
    indices = (
        torch.arange(rows, dtype=torch.int32) if kind == "paged_with_indices" else None
    )
    return PagedMQAMetadata(
        torch.zeros((rows, 2), dtype=torch.int32),
        (rows, 64, 32, 128, torch.int8, 39),
        indices,
    )


def _run_update(path, kind):
    rows = 4
    target = _schedule_target(kind, rows)
    builder_calls = []

    def builder(lens):
        builder_calls.append(lens.clone())
        return torch.full_like(lens, 7)

    paged_calls = []

    def fake_paged_mqa_metadata(context_lens, page, heads, dim, dtype, indices=None):
        paged_calls.append(
            (
                context_lens.clone(),
                page,
                heads,
                dim,
                dtype,
                indices.clone() if indices is not None else None,
            )
        )
        assert isinstance(target, PagedMQAMetadata)
        refreshed_indices = (
            torch.full_like(target.indices, 9) if target.indices is not None else None
        )
        return PagedMQAMetadata(
            torch.full_like(target.tensor, 5),
            target.config,
            refreshed_indices,
        )

    with (
        patch.object(kpool_plan, "_is_kpool_layout_enabled", return_value=True),
        patch.object(kpool_plan, "is_cuda", return_value=True),
        patch(
            "sglang.kernels.ops.attention.dsa.sail.mqa_logits.paged_mqa_metadata",
            side_effect=fake_paged_mqa_metadata,
        ),
        patch(
            "sglang.srt.layers.deep_gemm_wrapper.configure_deep_gemm_num_sms",
            side_effect=lambda sms: contextlib.nullcontext(),
        ),
        patch.object(
            kpool_plan,
            "build_pooled_page_table_64",
            return_value=torch.zeros((2, 4), dtype=torch.int32),
        ),
        patch.object(kpool_plan, "update_kpool_write_plan_cuda_graph"),
    ):
        if path == "pooled":
            metadata = SimpleNamespace(
                pooled_index_kpool=4,
                pooled_cache_seqlens_int32=torch.zeros(rows, dtype=torch.int32),
                pooled_real_page_table=torch.zeros((2, 4), dtype=torch.int32),
                real_page_table=torch.zeros((2, 8), dtype=torch.int32),
                pooled_paged_mqa_schedule_metadata=target,
                pooled_topk_v2_plan=None,
            )
            kpool_plan.update_pooled_paged_mqa_metadata(
                metadata,
                torch.tensor([0, 4, 8, 12], dtype=torch.int32),
                SimpleNamespace(
                    is_target_verify=lambda: False,
                    is_decode_or_idle=lambda: True,
                ),
                kpool=4,
                physical_page_size=64,
                index_page_size=64,
                schedule_builder=_sail_builder(builder),
            )
        else:
            plan = SimpleNamespace(
                req=torch.zeros(rows, dtype=torch.int32),
                write_start=torch.zeros(rows, dtype=torch.int32),
                tail_logical_start=torch.zeros(rows, dtype=torch.int32),
                write_loc=torch.zeros(rows, dtype=torch.int32),
                pool_seqlens_per_q=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
                seqlens_per_q=torch.zeros(rows, dtype=torch.int32),
                pool_context_lens_per_req=None,
                effective_n_per_batch=None,
                pool_schedule_metadata=target,
                pool_topk_v2_plan=None,
            )
            kpool_plan.update_kpool_write_plan(
                SimpleNamespace(kpool_write_plan=plan),
                write_start=torch.zeros(rows, dtype=torch.int32),
                req_pool_indices=torch.zeros(rows, dtype=torch.int32),
                real_page_table=torch.zeros((2, 8), dtype=torch.int32),
                kpool=4,
                physical_page_size=64,
                num_draft_tokens=1,
                forward_mode=SimpleNamespace(
                    is_target_verify=lambda: False,
                    is_decode_or_idle=lambda: True,
                    is_draft_extend_v2=lambda: False,
                ),
                index_page_size=64,
                schedule_builder=_sail_builder(builder),
            )

    if kind == "raw":
        assert len(builder_calls) == 1
        assert not paged_calls
        torch.testing.assert_close(target, torch.full((rows, 1), 7, dtype=torch.int32))
        return

    assert not builder_calls
    assert len(paged_calls) == 1
    context_lens, page, heads, dim, dtype, indices = paged_calls[0]
    assert (page, heads, dim, dtype) == (64, 32, 128, torch.int8)
    torch.testing.assert_close(
        context_lens, torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    )
    torch.testing.assert_close(target.tensor, torch.full_like(target.tensor, 5))
    if kind == "paged_with_indices":
        torch.testing.assert_close(indices, torch.arange(rows, dtype=torch.int32))
        torch.testing.assert_close(
            target.indices, torch.full((rows,), 9, dtype=torch.int32)
        )
    else:
        assert indices is None
        assert target.indices is None


@pytest.mark.parametrize("path", ["pooled", "kpool_plan"])
@pytest.mark.parametrize("kind", ["paged", "paged_with_indices", "raw"])
def test_pool_schedule_replay_preserves_schedule_type(path, kind):
    _run_update(path, kind)


@pytest.mark.parametrize(
    "sail,sm,fp4,force,dtype",
    [
        (False, 80, False, True, None),
        (True, 80, False, False, torch.int8),
        (True, 89, False, False, torch.float8_e4m3fn),
        (True, 89, True, False, torch.int8),
        (True, 89, False, True, torch.int8),
    ],
)
def test_dsv4_schedule_query_format(sail, sm, fp4, force, dtype):
    from sglang.srt.hardware_backend.sail import attention
    from sglang.srt.layers.attention import deepseek_v4_backend as v4

    b = SimpleNamespace(
        page_size=256,
        dsa_topk_backend=SimpleNamespace(should_use_topk_v2=lambda: False),
        enable_deepseek_v4_fp4_indexer=fp4,
    )
    if sail:
        cfg = SimpleNamespace(index_n_heads=32, index_head_dim=128)
        b.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=cfg)
        )
    core = SimpleNamespace(page_table=None, c4_topk_lengths_raw=torch.ones(6))
    with (
        patch.object(v4, "is_sail", return_value=sail),
        patch.object(v4, "get_platform", return_value=SimpleNamespace(is_sm120=False)),
        patch.object(
            attention, "get_platform", return_value=SimpleNamespace(device_sm=sm)
        ),
        patch.object(v4, "PagedIndexerMetadata", side_effect=SimpleNamespace),
        envs.SGLANG_SAIL_DSV4_USE_INT8.override(force),
    ):
        result = v4.DeepseekV4AttnBackend.init_forward_metadata_indexer(
            b, core, rows_per_request=3
        )
    assert result.q_dtype == dtype
    assert result.q_fp8_shape == (torch.Size((2, 3, 32, 128)) if sail else None)
