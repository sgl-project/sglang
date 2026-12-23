"""CPU unit tests for 1M-context DSA paged MQA chunking and static table sizing."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.kvcache import hisparse as hisparse_ops
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
    PrecomputedMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DeepseekSparseAttnMultiStepBackend,
    DSAMetadata,
    _eager_max_seqlen_k,
)
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_CAPTURE_MAX_BYTES,
    MQA_LOGITS_MAX_INT32_ELEMS,
    mqa_logits_max_rows_for_int32,
    mqa_logits_paged_chunk_units,
    mqa_logits_row_bytes,
)
from sglang.srt.managers import hisparse_coordinator
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseHiCacheBuffer
from sglang.srt.mem_cache.kv.decl import MHAGeometry, kv_layer_decls
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import (
    KVSizingInputs,
    estimate_default_max_running_requests,
    size_plan,
)
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    ("context_len", "batch_size", "next_n", "budget_bytes", "sm_count", "expected"),
    [
        # 256K zero-regression: normal decode & MTP batches fit unchunked.
        (262_144, 1, 4, 8 << 30, 148, None),
        (262_144, 64, 4, 8 << 30, 148, None),
        (262_144, 128, 4, 8 << 30, 148, None),
        # 1M small/medium batches fit when within budget & sm_count.
        (1_048_576, 1, 4, 8 << 30, 148, None),
        (1_048_576, 64, 4, 8 << 30, 148, None),
        # 1M B=256, next_n=4: capped by sm_count (148) or tighter budget (2 GiB -> 128).
        (1_048_576, 256, 4, 4_600_000_000, 148, 148),
        (1_048_576, 256, 4, 2 << 30, 148, 128),
        # Signed int32 boundary (2048 * 1M == 2^31) chunks even with huge 64 GiB budget.
        (1_048_576, 512, 4, 64 << 30, None, 511),
        (1_048_640, 512, 4, 64 << 30, None, 511),
        (1_048_576, 2048, 1, 64 << 30, None, 2047),
        (1_048_576, 2047, 1, 64 << 30, None, None),
    ],
)
def test_paged_chunk_units_256k_zero_regression_and_1m_int32_guard(
    context_len, batch_size, next_n, budget_bytes, sm_count, expected
):
    got = mqa_logits_paged_chunk_units(
        num_units=batch_size,
        unit_rows=next_n,
        max_seq_len=context_len,
        get_budget_bytes=lambda: budget_bytes,
        rocm=False,
        max_units_per_call=sm_count,
    )
    assert got == expected
    effective_units = batch_size if got is None else got
    aligned_cols = mqa_logits_row_bytes(context_len) // 4
    assert effective_units * next_n * aligned_cols <= MQA_LOGITS_MAX_INT32_ELEMS


def test_max_rows_for_int32_respects_256_alignment():
    assert mqa_logits_max_rows_for_int32(1_048_576) == 2047
    # 1_048_577 aligns up to 1_048_832 -> floor((2^31 - 1) / 1_048_832) == 2047
    assert mqa_logits_max_rows_for_int32(1_048_577) == 2047


def _make_stub_indexer(index_topk: int = 8, sm_count: int = 148) -> Indexer:
    class _PagedIndexer(Indexer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.index_topk = index_topk
            self.sm_count = sm_count
            self.n_heads = 4
            self.num_init_tokens = 0
            self.num_local_tokens = 0
            self.fp4_index_k = False
            self._hist_topk = None
            self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.DEEPGEMM
            self._mqa_logits_budget_bytes = {}

    return _PagedIndexer()


def _fake_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_len: int,
    clean_logits: bool = False,
) -> torch.Tensor:
    # Deterministic per-row scores encoding query row value + column index.
    b, next_n = q.shape[0], q.shape[1]
    rows = b * next_n
    q_flat = q.reshape(rows, -1)[:, 0].float()
    cols = torch.arange(max_len, dtype=torch.float32, device=q.device)
    bt_expanded = block_table.repeat_interleave(next_n, dim=0)
    page_bias = bt_expanded[:, 0].float() * 0.01
    return (
        torch.sin(q_flat[:, None] * 0.37 + cols[None, :] * 0.13)
        + page_bias[:, None]
        + weights[:, 0:1] * 0.05
    )


def _fake_topk_v2_paged(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
    out_raw_indices=None,
    *,
    deterministic: bool = False,
) -> None:
    assert metadata.shape[0] == scores.shape[0] + 1
    assert page_tables.shape[0] == scores.shape[0]
    topk = out_page_indices.shape[1]
    out_page_indices.fill_(-1)
    for row in range(scores.shape[0]):
        n = int(lengths[row].item())
        k = min(n, topk)
        if k <= 0:
            continue
        _, idx = torch.topk(scores[row, :n], k, dim=-1)
        pages = page_tables[row, idx // page_size]
        out_page_indices[row, :k] = (pages * page_size + (idx % page_size)).to(
            torch.int32
        )


@pytest.mark.parametrize(
    ("forward_mode", "batch_size", "next_n", "use_dg_native", "pad_rows"),
    [
        (ForwardMode.TARGET_VERIFY, 6, 4, True, 3),
        (ForwardMode.DECODE, 10, 1, False, 2),
        (ForwardMode.DRAFT_EXTEND_V2, 4, 4, False, 0),
    ],
)
@pytest.mark.parametrize("capture_mode", [True, False])
def test_get_topk_paged_chunked_matches_unchunked_capture_and_eager(
    forward_mode, batch_size, next_n, use_dg_native, pad_rows, capture_mode
):
    page_size = 64
    num_pages = 4
    max_seq_len = num_pages * page_size  # 256 (multiple of 256)
    q_offset = batch_size * next_n
    total_q = q_offset + pad_rows
    topk = 8

    torch.manual_seed(42)
    q_fp8 = torch.randn(total_q, 4, 8, dtype=torch.float32)
    weights = torch.randn(total_q, 4, 1, dtype=torch.float32)
    kv_cache_flat = torch.zeros(16, page_size * Indexer._HEAD_DIM_WITH_SF)
    real_page_table = torch.randint(0, 16, (q_offset, num_pages), dtype=torch.int32)
    if next_n > 1:
        real_page_table = (
            real_page_table[::next_n].repeat_interleave(next_n, dim=0).contiguous()
        )
    seqlens_b = torch.randint(16, max_seq_len + 1, (batch_size,), dtype=torch.int32)
    seqlens_expanded = seqlens_b.repeat_interleave(next_n)
    ctx_2d = (
        seqlens_b[:, None].expand(batch_size, next_n).contiguous()
        if use_dg_native
        else seqlens_expanded[:, None].contiguous()
    )
    full_plan = torch.zeros((q_offset + 1, 2), dtype=torch.int32)
    attn_metadata = SimpleNamespace(
        real_page_table=real_page_table,
        page_table_1=None,
        page_size=page_size,
        cache_seqlens_int32=seqlens_b,
        dsa_seqlens_expanded=seqlens_expanded,
        dsa_extend_seq_lens_list=[next_n] * batch_size,
        cu_seqlens_q=torch.arange(q_offset + 1, dtype=torch.int32),
        topk_indices_offset=None,
        topk_v2_plan=full_plan,
        token_to_batch_idx=None,
        prefill_cp_sharded=False,
    )
    metadata = DSAIndexerMetadata(
        attn_metadata=attn_metadata,
        topk_transform_method=TopkTransformMethod.PAGED,
        topk_backend=DSATopKBackend.SGL_KERNEL,
        paged_mqa_schedule_metadata=torch.zeros((8, 2), dtype=torch.int32),
        paged_mqa_ctx_lens_2d=ctx_2d,
    )
    forward_batch = SimpleNamespace(forward_mode=forward_mode)
    fake_pool = SimpleNamespace(
        index_page_size=page_size,
        get_index_k_with_scale_buffer=lambda layer_id: kv_cache_flat,
    )

    def _run_case(budget_bytes: int, sm_count: int):
        indexer = _make_stub_indexer(index_topk=topk, sm_count=sm_count)
        observed_chunk_rows = []
        plan_calls = []

        def _paged_fn(q, kv, w, ctx, bt, sched, max_len, clean_logits=False):
            observed_chunk_rows.append(q.shape[0] * q.shape[1])
            return _fake_paged_mqa_logits(
                q, kv, w, ctx, bt, sched, max_len, clean_logits=clean_logits
            )

        def _fake_plan(lens):
            plan_calls.append(lens.shape[0])
            return torch.zeros((lens.shape[0] + 1, 2), dtype=torch.int32)

        indexer._paged_mqa_logits = _paged_fn
        mock_static = mock.MagicMock(return_value=budget_bytes)
        mock_eager = mock.MagicMock(return_value=budget_bytes)
        mock_sched_fn = mock.MagicMock(
            side_effect=lambda ctx, bs, sms: torch.zeros(
                (sms + 1, 2), dtype=torch.int32
            )
        )
        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
            mock.patch.object(dsa_indexer, "_is_cuda", True),
            mock.patch.object(dsa_indexer, "_is_hip", False),
            mock.patch.object(dsa_indexer, "_is_xpu", False),
            mock.patch.object(
                dsa_indexer, "get_token_to_kv_pool", return_value=fake_pool
            ),
            mock.patch.object(dsa_indexer, "_index_k_dcp", return_value=(1, 0)),
            mock.patch.object(
                dsa_indexer, "get_is_capture_mode", return_value=capture_mode
            ),
            mock.patch(
                "torch.cuda.is_current_stream_capturing", return_value=capture_mode
            ),
            mock.patch.object(
                dsa_indexer, "mqa_logits_static_budget_bytes", mock_static
            ),
            mock.patch.object(dsa_indexer, "mqa_logits_budget_bytes", mock_eager),
            mock.patch.object(
                dsa_indexer,
                "resolve_paged_mqa_logits_metadata_fn",
                return_value=mock_sched_fn,
            ),
            mock.patch(
                "sglang.srt.layers.attention.mqa_logits_utils.MQA_LOGITS_STATIC_SKIP_ELEMS",
                1,
            ),
            mock.patch(
                "sglang.kernels.ops.attention.dsv4.topk.topk_transform_paged_v2",
                side_effect=_fake_topk_v2_paged,
            ),
            mock.patch(
                "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
                side_effect=_fake_plan,
            ),
        ):
            out = indexer._get_topk_paged(forward_batch, 0, q_fp8, weights, metadata)
        return out, observed_chunk_rows, plan_calls, mock_static, mock_eager, indexer

    # Unchunked reference: budget covers everything.
    ref_out, ref_chunks, ref_plans, _, _, _ = _run_case(
        budget_bytes=1 << 30, sm_count=148
    )
    assert ref_chunks == [q_offset]
    assert ref_plans == []

    # Chunked run: force budget to 2 units per chunk.
    row_bytes = mqa_logits_row_bytes(max_seq_len)
    unit_rows = next_n if use_dg_native else 1
    chunk_budget = 2 * unit_rows * row_bytes
    chunk_out, chunk_rows, chunk_plans, mock_static, mock_eager, chunk_indexer = (
        _run_case(budget_bytes=chunk_budget, sm_count=148)
    )

    assert len(chunk_rows) > 1
    assert max(chunk_rows) <= 2 * unit_rows
    assert sum(chunk_rows) == q_offset
    assert sum(chunk_plans) == q_offset
    assert torch.equal(chunk_out, ref_out)
    if pad_rows > 0:
        assert (chunk_out[q_offset:] == -1).all()

    if capture_mode:
        mock_static.assert_called_once()
        mock_eager.assert_not_called()
        assert chunk_indexer._mqa_logits_budget_bytes == {}
    else:
        mock_eager.assert_called_once()
        mock_static.assert_not_called()
        assert chunk_indexer._mqa_logits_budget_bytes == {0: chunk_budget}


def test_get_topk_paged_capture_caps_budget_at_capture_max_bytes():
    page_size = 64
    num_pages = 4
    max_seq_len = num_pages * page_size
    batch_size = 6
    next_n = 4
    q_offset = batch_size * next_n
    row_bytes = mqa_logits_row_bytes(max_seq_len)

    q_fp8 = torch.randn(q_offset, 4, 8, dtype=torch.float32)
    weights = torch.randn(q_offset, 4, 1, dtype=torch.float32)
    kv_cache_flat = torch.zeros(16, page_size * Indexer._HEAD_DIM_WITH_SF)
    real_page_table = torch.randint(0, 16, (q_offset, num_pages), dtype=torch.int32)
    seqlens_b = torch.full((batch_size,), 128, dtype=torch.int32)
    seqlens_expanded = seqlens_b.repeat_interleave(next_n)
    attn_metadata = SimpleNamespace(
        real_page_table=real_page_table,
        page_table_1=None,
        page_size=page_size,
        cache_seqlens_int32=seqlens_b,
        dsa_seqlens_expanded=seqlens_expanded,
        dsa_extend_seq_lens_list=[next_n] * batch_size,
        cu_seqlens_q=torch.arange(q_offset + 1, dtype=torch.int32),
        topk_indices_offset=None,
        topk_v2_plan=torch.zeros((q_offset + 1, 2), dtype=torch.int32),
    )
    metadata = DSAIndexerMetadata(
        attn_metadata=attn_metadata,
        topk_transform_method=TopkTransformMethod.PAGED,
        topk_backend=DSATopKBackend.SGL_KERNEL,
        paged_mqa_schedule_metadata=torch.zeros((8, 2), dtype=torch.int32),
        paged_mqa_ctx_lens_2d=seqlens_b[:, None]
        .expand(batch_size, next_n)
        .contiguous(),
    )
    indexer = _make_stub_indexer(index_topk=8, sm_count=148)
    observed_rows = []

    def _recording_mqa(q, *args, **kwargs):
        observed_rows.append(q.shape[0] * q.shape[1])
        return _fake_paged_mqa_logits(q, *args, **kwargs)

    indexer._paged_mqa_logits = _recording_mqa
    fake_pool = SimpleNamespace(
        index_page_size=page_size,
        get_index_k_with_scale_buffer=lambda layer_id: kv_cache_flat,
    )
    assert MQA_LOGITS_CAPTURE_MAX_BYTES == (1 << 30)
    cap_bytes = 2 * next_n * row_bytes
    with (
        envs.SGLANG_DSA_FUSE_TOPK.override(True),
        envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        mock.patch.object(dsa_indexer, "_is_cuda", True),
        mock.patch.object(dsa_indexer, "_is_hip", False),
        mock.patch.object(dsa_indexer, "_is_xpu", False),
        mock.patch.object(dsa_indexer, "get_token_to_kv_pool", return_value=fake_pool),
        mock.patch.object(dsa_indexer, "_index_k_dcp", return_value=(1, 0)),
        mock.patch.object(dsa_indexer, "get_is_capture_mode", return_value=True),
        mock.patch.object(
            dsa_indexer, "mqa_logits_static_budget_bytes", return_value=cap_bytes * 10
        ),
        mock.patch.object(dsa_indexer, "MQA_LOGITS_CAPTURE_MAX_BYTES", cap_bytes),
        mock.patch.object(
            dsa_indexer,
            "resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs, sms: torch.zeros(
                (sms + 1, 2), dtype=torch.int32
            ),
        ),
        mock.patch(
            "sglang.srt.layers.attention.mqa_logits_utils.MQA_LOGITS_STATIC_SKIP_ELEMS",
            1,
        ),
        mock.patch(
            "sglang.kernels.ops.attention.dsv4.topk.topk_transform_paged_v2",
            side_effect=_fake_topk_v2_paged,
        ),
        mock.patch(
            "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
            side_effect=lambda lens: torch.zeros(
                (lens.shape[0] + 1, 2), dtype=torch.int32
            ),
        ),
    ):
        indexer._get_topk_paged(
            SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY),
            0,
            q_fp8,
            weights,
            metadata,
        )
    assert observed_rows == [8, 8, 8]


def test_get_topk_paged_dcp_uses_static_budget_and_slices_dcp_outputs():
    page_size = 64
    num_pages = 4
    max_seq_len = num_pages * page_size
    batch_size = 6
    topk = 8

    q_fp8 = torch.randn(batch_size, 4, 8, dtype=torch.float32)
    weights = torch.randn(batch_size, 4, 1, dtype=torch.float32)
    kv_cache_flat = torch.zeros(16, page_size * Indexer._HEAD_DIM_WITH_SF)
    real_page_table = torch.randint(0, 16, (batch_size, num_pages), dtype=torch.int32)
    seqlens_b = torch.full((batch_size,), 128, dtype=torch.int32)
    dcp_topk_length = torch.zeros(batch_size, dtype=torch.int32)
    attn_metadata = SimpleNamespace(
        real_page_table=real_page_table,
        page_table_1=None,
        page_size=page_size,
        cache_seqlens_int32=seqlens_b,
        dsa_seqlens_expanded=seqlens_b,
        dsa_extend_seq_lens_list=[1] * batch_size,
        cu_seqlens_q=torch.arange(batch_size + 1, dtype=torch.int32),
        topk_indices_offset=None,
        topk_v2_plan=torch.zeros((batch_size + 1, 2), dtype=torch.int32),
        dcp_topk_length=dcp_topk_length,
    )
    metadata = DSAIndexerMetadata(
        attn_metadata=attn_metadata,
        topk_transform_method=TopkTransformMethod.PAGED,
        topk_backend=DSATopKBackend.SGL_KERNEL,
        paged_mqa_schedule_metadata=torch.zeros((8, 2), dtype=torch.int32),
        paged_mqa_ctx_lens_2d=seqlens_b[:, None].contiguous(),
        dcp_size=2,
    )
    indexer = _make_stub_indexer(index_topk=topk, sm_count=148)
    indexer._paged_mqa_logits = _fake_paged_mqa_logits
    fake_pool = SimpleNamespace(
        index_page_size=page_size,
        get_index_k_with_scale_buffer=lambda layer_id: kv_cache_flat,
    )
    dcp_chunk_sizes = []

    def _fake_dcp_local_topk(logits, local_lens, global_lens, bt, k, ps, plan, out_len):
        rows = logits.shape[0]
        assert plan.shape[0] == rows + 1
        dcp_chunk_sizes.append(rows)
        out_len.fill_(k)
        return torch.full((rows, k), rows, dtype=torch.int32)

    mock_static = mock.MagicMock(return_value=2 * mqa_logits_row_bytes(max_seq_len))
    mock_eager = mock.MagicMock()
    with (
        mock.patch.object(dsa_indexer, "_is_cuda", True),
        mock.patch.object(dsa_indexer, "_is_hip", False),
        mock.patch.object(dsa_indexer, "_is_xpu", False),
        mock.patch.object(dsa_indexer, "get_token_to_kv_pool", return_value=fake_pool),
        mock.patch.object(dsa_indexer, "_index_k_dcp", return_value=(2, 0)),
        mock.patch.object(dsa_indexer, "get_is_capture_mode", return_value=False),
        mock.patch.object(
            dsa_indexer,
            "get_platform",
            return_value=SimpleNamespace(is_sm100=False),
        ),
        mock.patch.object(dsa_indexer, "mqa_logits_static_budget_bytes", mock_static),
        mock.patch.object(dsa_indexer, "mqa_logits_budget_bytes", mock_eager),
        mock.patch.object(
            dsa_indexer,
            "resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs, sms: torch.zeros(
                (sms + 1, 2), dtype=torch.int32
            ),
        ),
        mock.patch.object(
            dsa_indexer, "dcp_local_topk", side_effect=_fake_dcp_local_topk
        ),
        mock.patch(
            "sglang.srt.layers.attention.mqa_logits_utils.MQA_LOGITS_STATIC_SKIP_ELEMS",
            1,
        ),
        mock.patch(
            "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
            side_effect=lambda lens: torch.zeros(
                (lens.shape[0] + 1, 2), dtype=torch.int32
            ),
        ),
    ):
        out = indexer._get_topk_paged(
            SimpleNamespace(forward_mode=ForwardMode.DECODE),
            0,
            q_fp8,
            weights,
            metadata,
        )

    assert dcp_chunk_sizes == [2, 2, 2]
    assert out.shape == (batch_size, topk)
    assert (dcp_topk_length == topk).all()
    mock_static.assert_called_once()
    mock_eager.assert_not_called()


def _make_stub_dsa_backend(
    *,
    spec_draft_tokens: int = 0,
    hisparse: object = None,
    index_kpool: int = 1,
    use_fused_topk: bool = True,
    topk_backend: DSATopKBackend = DSATopKBackend.SGL_KERNEL,
    physical_page_size: int = 64,
    context_len: int = 4096,
) -> DeepseekSparseAttnBackend:
    class _GraphBackend(DeepseekSparseAttnBackend):
        def __init__(self):
            self.device = "cpu"
            self.physical_page_size = physical_page_size
            self.real_page_span = physical_page_size
            self.hisparse_coordinator = hisparse
            self.speculative_num_draft_tokens = spec_draft_tokens
            self.dsa_index_kpool = index_kpool
            self.use_fused_topk = use_fused_topk
            self.dsa_topk_backend = topk_backend
            self.dsa_index_topk = 2048
            self.dsa_decode_impl = "trtllm"
            self._trtllm_fused_q = False
            self._flashmla_kv_pad_q_in_place = False
            self._memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
            self._multi_ctas_kv_counter_buffer = None
            self.req_to_token = torch.zeros((4, context_len), dtype=torch.int32)
            self.max_kv_len = context_len
            self.experimental_kpool_metadata_fusion = False
            self.draft_decode_len = 0
            self.topk = 1
            self._is_draft_worker = False
            self._skip_prefill = False

    return _GraphBackend()


@pytest.mark.parametrize(
    ("kwargs", "expected_drop"),
    [
        ({}, True),
        ({"spec_draft_tokens": 4}, True),
        ({"hisparse": object()}, True),
        ({"spec_draft_tokens": 4, "hisparse": object()}, True),
        ({"index_kpool": 4}, False),
        ({"topk_backend": DSATopKBackend.FLASHINFER}, False),
        ({"topk_backend": DSATopKBackend.TORCH}, False),
        ({"use_fused_topk": False}, False),
        ({"physical_page_size": 1}, False),
    ],
)
def test_dsa_drop_wide_page_table_config_matrix(kwargs, expected_drop):
    backend = _make_stub_dsa_backend(**kwargs)
    with (
        envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.is_cuda", return_value=True
        ),
        mock.patch("sglang.srt.layers.attention.dsa_backend._is_hip", False),
        mock.patch.object(backend, "_init_window_write_buffer"),
    ):
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)

    assert backend.dsa_drop_wide_page_table is expected_drop
    assert (backend.decode_cuda_graph_metadata["page_table"] is None) is expected_drop
    if expected_drop:
        real_pt = backend.decode_cuda_graph_metadata["real_page_table"]
        assert real_pt is not None
        assert real_pt.shape == (16, 4096 // 64)
    else:
        assert backend.decode_cuda_graph_metadata["page_table"].shape == (16, 4096)


def test_mtp_precompute_and_replay_support_dropped_wide_page_table():
    bs = 2
    max_len = 256
    real_cols = max_len // 64

    def _make_graph_backend():
        b = _make_stub_dsa_backend(spec_draft_tokens=4, context_len=max_len)
        b.dsa_drop_wide_page_table = True
        b.dsa_shards_index_k = False
        b.decode_cuda_graph_metadata = {
            bs: DSAMetadata(
                page_size=64,
                cache_seqlens_int32=torch.zeros(bs, dtype=torch.int32),
                max_seq_len_q=1,
                max_seq_len_k=max_len,
                cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32),
                cu_seqlens_k=torch.zeros(bs + 1, dtype=torch.int32),
                page_table_1=None,
                real_page_table=torch.zeros((bs, real_cols), dtype=torch.int32),
                dsa_cache_seqlens_int32=torch.zeros(bs, dtype=torch.int32),
                dsa_cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32),
                dsa_cu_seqlens_k=torch.zeros(bs + 1, dtype=torch.int32),
                dsa_seqlens_expanded=torch.zeros(bs, dtype=torch.int32),
                dsa_extend_seq_lens_list=[1] * bs,
                paged_mqa_schedule_metadata=torch.zeros((4, 2), dtype=torch.int32),
                paged_mqa_ctx_lens_2d=torch.zeros((bs, 1), dtype=torch.int32),
                topk_v2_plan=torch.zeros((bs + 1, 2), dtype=torch.int32),
            )
        }
        b.set_dsa_prefill_impl = mock.MagicMock()
        b._update_kpool_metadata_from_precomputed = mock.MagicMock()
        b._copy_kpool_metadata_from_sibling = mock.MagicMock()
        return b

    backends = [_make_graph_backend() for _ in range(3)]
    fused_decode_calls = []

    def _fake_fused_decode(**kw):
        fused_decode_calls.append(kw)
        assert kw["page_table_1"] is None
        kw["cache_seqlens"].copy_(kw["seq_lens"].to(torch.int32))
        kw["cu_seqlens_k"][0] = 0
        kw["cu_seqlens_k"][1:].copy_(torch.cumsum(kw["cache_seqlens"], dim=0))
        kw["dsa_cache_seqlens"].copy_(kw["cache_seqlens"])
        kw["dsa_cu_seqlens_k"].copy_(kw["cu_seqlens_k"])
        kw["real_page_table"].fill_(7)

    backends[0]._fused_decode_metadata = _fake_fused_decode

    with mock.patch(
        "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend",
        side_effect=backends,
    ):
        multi = DeepseekSparseAttnMultiStepBackend(
            SimpleNamespace(runner_ids=None), topk=1, speculative_num_steps=4
        )

    seq_lens = torch.tensor([128, 192], dtype=torch.int32)
    req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)
    fb = SimpleNamespace(
        batch_size=bs,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
    )

    with (
        mock.patch(
            "sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute._is_cuda", True
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.is_cuda", return_value=True
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa.dsa_metadata_manager.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs_, sms: torch.full((4, 2), 3, dtype=torch.int32),
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_num_sms", return_value=3
        ),
        mock.patch(
            "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
            return_value=torch.full((bs + 1, 2), 5, dtype=torch.int32),
        ),
        mock.patch(
            "sglang.kernels.ops.attention.dsa.fused_metadata_copy.fused_metadata_copy_cuda",
            side_effect=AssertionError(
                "wide fused copy must not run when page_table_1 is None"
            ),
        ),
        mock.patch(
            "sglang.kernels.ops.attention.dsa.fused_metadata_copy.fused_metadata_copy_multi_cuda",
            side_effect=AssertionError(
                "wide multi copy must not run when page_table_1 is None"
            ),
        ),
    ):
        multi._init_forward_metadata_replay(fb)

    assert len(fused_decode_calls) == 1
    for b in backends:
        md = b.forward_metadata
        assert md.page_table_1 is None
        assert torch.equal(md.cache_seqlens_int32, seq_lens)
        assert (md.real_page_table == 7).all()
        assert (md.paged_mqa_schedule_metadata == 3).all()
        assert (md.topk_v2_plan == 5).all()

    # Also verify _precompute_target_verify_mode drops page_indices cleanly.
    verify_backend = _make_graph_backend()
    verify_backend.decode_cuda_graph_metadata[bs] = DSAMetadata(
        page_size=64,
        cache_seqlens_int32=torch.zeros(bs, dtype=torch.int32),
        max_seq_len_q=1,
        max_seq_len_k=max_len,
        cu_seqlens_q=torch.arange(bs * 4 + 1, dtype=torch.int32),
        cu_seqlens_k=torch.zeros(bs + 1, dtype=torch.int32),
        page_table_1=None,
        real_page_table=torch.zeros((bs * 4, real_cols), dtype=torch.int32),
        dsa_cache_seqlens_int32=torch.zeros(bs * 4, dtype=torch.int32),
        dsa_cu_seqlens_q=torch.arange(bs * 4 + 1, dtype=torch.int32),
        dsa_cu_seqlens_k=torch.zeros(bs * 4 + 1, dtype=torch.int32),
        dsa_seqlens_expanded=torch.zeros(bs * 4, dtype=torch.int32),
        dsa_extend_seq_lens_list=[1] * (bs * 4),
    )

    def _fake_fused_verify(**kw):
        assert kw["page_table_1"] is None
        kw["real_page_table"].fill_(9)

    verify_backend._fused_verify_metadata = _fake_fused_verify
    with mock.patch(
        "sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute._is_cuda", True
    ):
        precomputed = verify_backend._precompute_target_verify_mode(
            bs, req_pool_indices, seq_lens, seq_lens
        )
    assert isinstance(precomputed, PrecomputedMetadata)
    assert precomputed.page_indices is None
    assert precomputed.real_page_table.shape == (bs * 4, real_cols)
    assert (precomputed.real_page_table == 9).all()


def test_default_max_running_requests_sizing_256k_zero_regression_and_1m_cap(caplog):
    # <= 256K: bit-for-bit unchanged [2048, 4096] floor/ceil.
    assert estimate_default_max_running_requests(100_000, 65_536) == 2048
    assert estimate_default_max_running_requests(600_000, 65_536) == 4096
    assert estimate_default_max_running_requests(500_000, 262_144) == 2048
    assert estimate_default_max_running_requests(3_000_000, 262_144) == 4096

    # > 256K: scales default req_to_token cap to <= 2 GiB (floor 128).
    assert estimate_default_max_running_requests(1_000_000, 524_288) == 1024
    assert estimate_default_max_running_requests(1_000_000, 1_048_576) == 512
    assert estimate_default_max_running_requests(10_000_000, 1_048_576) == 512
    assert estimate_default_max_running_requests(1_000_000, 2_097_152) == 256
    assert estimate_default_max_running_requests(1_000_000, 8_388_608) == 128

    # KVCacheConfigurator.resolve_max_num_reqs default vs explicit warning at 1M.
    kvc = SimpleNamespace(
        attn_dp_size=1,
        mambaish_config=None,
        model_config=SimpleNamespace(context_len=1_048_576),
        _unified_sized=None,
        _post_capture_decode_graph_max_bs=lambda: None,
    )
    mem_cfg = SimpleNamespace(enable_unified_memory=False)
    with (
        mock.patch.object(kv_cache_configurator, "get_memory", return_value=mem_cfg),
        mock.patch.object(
            kv_cache_configurator,
            "get_schedule",
            return_value=SimpleNamespace(max_running_requests=None),
        ),
    ):
        assert KVCacheConfigurator.resolve_max_num_reqs(kvc, 2_000_000) == 512

    with (
        caplog.at_level(logging.WARNING),
        mock.patch.object(kv_cache_configurator, "get_memory", return_value=mem_cfg),
        mock.patch.object(
            kv_cache_configurator,
            "get_schedule",
            return_value=SimpleNamespace(max_running_requests=2048),
        ),
    ):
        resolved = KVCacheConfigurator.resolve_max_num_reqs(kvc, 2_000_000)
    assert resolved == 2048
    assert any("req_to_token" in rec.message for rec in caplog.records)

    # DSV4PoolConfigurator stays in lockstep.
    dsv4_cfg = SimpleNamespace(
        requested_max_running_requests_per_worker=None,
        bytes_per_full_token=576.0,
        context_len=1_048_576,
    )
    assert (
        DSV4PoolConfigurator._resolve_max_running_requests_per_worker(
            dsv4_cfg, 576 * 1_000_000
        )
        == 512
    )

    # Unified KV sizing stays in lockstep.
    geom = MHAGeometry(
        head_num=1, head_dim=16, v_head_dim=16, kv_cache_dtype=torch.float16
    )
    plan = plan_kv_storage(
        kv_layer_decls(full_layer_ids=(0,), full_geometry=geom), page_size=4
    )
    sized_1m = size_plan(
        plan,
        KVSizingInputs(
            budget_bytes=8 << 30,
            context_len=1_048_576,
            req_to_token_row_width=1_048_576,
            alignment=4096,
        ),
    )
    assert sized_1m.max_running_requests == 512


def test_hisparse_host_locs_int32_narrowing_bounds_and_kernel_dispatch():
    # 1) HiSparseHiCacheBuffer uses int32 on non-XPU and checks host_pool.size bounds.
    pool = SimpleNamespace(
        page_size=64,
        layer_num=2,
        size=1024,
        index_k_with_scale_buffer=[torch.zeros((64, 16), dtype=torch.uint8)],
        kv_buffer=[torch.zeros((1024, 16), dtype=torch.uint8) for _ in range(2)],
    )
    req_pool = SimpleNamespace(req_to_token=torch.full((4, 256), -1, dtype=torch.int32))

    with mock.patch(
        "sglang.srt.mem_cache.hisparse_memory_pool.is_xpu", return_value=False
    ):
        buf = HiSparseHiCacheBuffer(
            req_to_token_pool=req_pool,
            token_to_kv_pool=pool,
            top_k=64,
            buffer_tokens=64,
            block_size=256,
            device="cpu",
        )
    assert buf.host_locs.dtype == torch.int32
    assert buf.host_locs.numel() * buf.host_locs.element_size() == 4 * 256 * 4

    oversized_host = SimpleNamespace(
        size=torch.iinfo(torch.int32).max + 1, data_refs=[]
    )
    with pytest.raises(ValueError, match="index capacity"):
        buf.attach_host_pool(oversized_host)

    with mock.patch(
        "sglang.srt.mem_cache.hisparse_memory_pool.is_xpu", return_value=True
    ):
        buf_xpu = HiSparseHiCacheBuffer(
            req_to_token_pool=req_pool,
            token_to_kv_pool=pool,
            top_k=64,
            buffer_tokens=64,
            block_size=256,
            device="cpu",
        )
    assert buf_xpu.host_locs.dtype == torch.int64

    # 1b) HiSparseCoordinator req_to_host_pool dtype resolution.
    with mock.patch.object(hisparse_coordinator, "is_xpu", return_value=False):
        assert hisparse_coordinator._resolve_host_loc_dtype(1_000_000) == torch.int32
        assert (
            hisparse_coordinator._resolve_host_loc_dtype(torch.iinfo(torch.int32).max)
            == torch.int32
        )
        assert (
            hisparse_coordinator._resolve_host_loc_dtype(
                torch.iinfo(torch.int32).max + 1
            )
            == torch.int64
        )
        assert hisparse_coordinator._resolve_host_loc_dtype(None) == torch.int64
    with mock.patch.object(hisparse_coordinator, "is_xpu", return_value=True):
        assert hisparse_coordinator._resolve_host_loc_dtype(1_000_000) == torch.int64

    # 2) HiSparseHostPoolMixin writes int32 into req_to_host_pool and returns int64 slices.
    class _DummyHostPool(HiSparseHostPoolMixin):
        page_size = 4

        def alloc(self, n: int):
            return torch.arange(100, 100 + n, dtype=torch.int64)

    host_pool = _DummyHostPool()
    req_to_host_pool = torch.full((2, 16), -1, dtype=torch.int32)
    alloc_len = torch.zeros(2, dtype=torch.int64)
    got = host_pool.alloc_paged_token_slots(req_to_host_pool, alloc_len, 1, 0, 6)
    assert req_to_host_pool.dtype == torch.int32
    assert got.dtype == torch.int64
    assert got.tolist() == [100, 101, 102, 103, 104, 105]
    freed = host_pool.allocated_host_indices(req_to_host_pool, 1, int(alloc_len[1]))
    assert freed.dtype == torch.int64
    assert freed.tolist() == list(range(100, 108))

    # 3) Kernel wrapper dispatches host_locs_is_int32 and rejects unsupported dtypes.
    for dtype, expected_flag in ((torch.int32, True), (torch.int64, False)):
        fake_mod = mock.MagicMock()
        with mock.patch.object(
            hisparse_ops, "_jit_sparse_module", return_value=fake_mod
        ) as mock_jit:
            hisparse_ops.load_cache_to_device_buffer_mla(
                top_k_tokens=torch.zeros((1, 4), dtype=torch.int32),
                device_buffer_tokens=torch.zeros((2, 4), dtype=torch.int32),
                host_cache_locs=torch.zeros((2, 16), dtype=dtype),
                device_buffer_locs=torch.zeros((2, 4), dtype=torch.int32),
                host_cache=torch.zeros((16, 8), dtype=torch.uint8),
                device_buffer=torch.zeros((16, 8), dtype=torch.uint8),
                top_k_device_locs=torch.zeros((1, 4), dtype=torch.int32),
                req_pool_indices=torch.zeros((1,), dtype=torch.int64),
                seq_lens=torch.ones((1,), dtype=torch.int32),
                lru_slots=torch.zeros((2, 4), dtype=torch.int16),
                item_size_bytes=8,
                num_top_k=4,
                hot_buffer_size=4,
            )
        assert mock_jit.call_args.kwargs["host_locs_is_int32"] is expected_flag
        fake_mod.load_cache_to_device_buffer.assert_called_once()

    with pytest.raises(ValueError, match="host_cache_locs must be int32 or int64"):
        hisparse_ops.load_cache_to_device_buffer_mla(
            top_k_tokens=torch.zeros((1, 4), dtype=torch.int32),
            device_buffer_tokens=torch.zeros((2, 4), dtype=torch.int32),
            host_cache_locs=torch.zeros((2, 16), dtype=torch.int16),
            device_buffer_locs=torch.zeros((2, 4), dtype=torch.int32),
            host_cache=torch.zeros((16, 8), dtype=torch.uint8),
            device_buffer=torch.zeros((16, 8), dtype=torch.uint8),
            top_k_device_locs=torch.zeros((1, 4), dtype=torch.int32),
            req_pool_indices=torch.zeros((1,), dtype=torch.int64),
            seq_lens=torch.ones((1,), dtype=torch.int32),
            lru_slots=torch.zeros((2, 4), dtype=torch.int16),
            item_size_bytes=8,
            num_top_k=4,
            hot_buffer_size=4,
        )

    # Also validate load_cache_to_device_buffer_spec_mla dtype dispatch & rejection.
    spec_state = hisparse_ops.HiSparseSpecState(
        cache_index=torch.zeros((2, 2, 16), dtype=torch.int64),
        cache_policy=torch.zeros((3, 1024), dtype=torch.int32),
        scratch_locs=torch.zeros((2, 2048), dtype=torch.int32),
        scratch_state=torch.zeros((3, 10240), dtype=torch.int32),
    )
    for dtype, expected_flag in ((torch.int32, True), (torch.int64, False)):
        fake_mod = mock.MagicMock()
        with mock.patch.object(
            hisparse_ops, "_jit_spec_module", return_value=fake_mod
        ) as mock_spec_jit:
            hisparse_ops.load_cache_to_device_buffer_spec_mla(
                top_k_tokens=torch.zeros((1, 2, 1024), dtype=torch.int32),
                device_buffer_tokens=torch.zeros((2, 1088), dtype=torch.int32),
                host_cache_locs=torch.zeros((2, 16), dtype=dtype),
                device_buffer_locs=torch.zeros((2, 1088), dtype=torch.int32),
                host_cache=torch.zeros((16, 8), dtype=torch.uint8),
                device_buffer=torch.zeros((16, 8), dtype=torch.uint8),
                top_k_device_locs=torch.zeros((1, 2, 1024), dtype=torch.int32),
                req_pool_indices=torch.zeros((1,), dtype=torch.int64),
                seq_lens=torch.ones((2,), dtype=torch.int32),
                state=spec_state,
                num_real_reqs=torch.ones((1,), dtype=torch.int32),
            )
        assert mock_spec_jit.call_args.args[-1] is expected_flag
        fake_mod.load_cache_to_device_buffer_spec.assert_called_once()

    with pytest.raises(ValueError, match="host_cache_locs must be int32 or int64"):
        hisparse_ops.load_cache_to_device_buffer_spec_mla(
            top_k_tokens=torch.zeros((1, 2, 1024), dtype=torch.int32),
            device_buffer_tokens=torch.zeros((2, 1088), dtype=torch.int32),
            host_cache_locs=torch.zeros((2, 16), dtype=torch.int16),
            device_buffer_locs=torch.zeros((2, 1088), dtype=torch.int32),
            host_cache=torch.zeros((16, 8), dtype=torch.uint8),
            device_buffer=torch.zeros((16, 8), dtype=torch.uint8),
            top_k_device_locs=torch.zeros((1, 2, 1024), dtype=torch.int32),
            req_pool_indices=torch.zeros((1,), dtype=torch.int64),
            seq_lens=torch.ones((2,), dtype=torch.int32),
            state=spec_state,
            num_real_reqs=torch.ones((1,), dtype=torch.int32),
        )


def test_topk_backend_row_slice_legacy_and_unfused_paths():
    # Verify legacy sgl_kernel and unfused torch paths honor row_slice cleanly.
    page_table_1 = torch.arange(6 * 16, dtype=torch.int32).view(6, 16)
    attn_md = SimpleNamespace(
        real_page_table=None,
        page_table_1=page_table_1,
        cu_seqlens_q=torch.arange(7, dtype=torch.int32),
        topk_indices_offset=None,
        token_to_batch_idx=None,
        prefill_cp_sharded=False,
    )
    logits = torch.randn(2, 16, dtype=torch.float32)
    lengths = torch.tensor([10, 12], dtype=torch.int32)
    row_slice = slice(2, 4)

    # Unfused torch backend
    unfused = DSATopKBackend.TORCH.topk_transform(
        logits=logits,
        lengths=lengths,
        topk=4,
        topk_transform_method=TopkTransformMethod.PAGED,
        attn_metadata=attn_md,
        force_unfused_topk=True,
        row_slice=row_slice,
    )
    assert unfused.shape == (2, 4)

    # Legacy sgl_kernel fused backend
    captured = {}

    def _fake_fast_topk_fused(
        *, score, lengths, page_table_size_1, cu_seqlens_q, topk, row_starts
    ):
        captured["pt"] = page_table_size_1
        captured["cu"] = cu_seqlens_q
        return torch.zeros((score.shape[0], topk), dtype=torch.int32)

    fake_sgl_kernel = SimpleNamespace(
        fast_topk_transform_fused=_fake_fast_topk_fused,
        fast_topk_transform_ragged_fused=mock.MagicMock(),
    )
    with (
        envs.SGLANG_DSA_FUSE_TOPK.override(True),
        envs.SGLANG_OPT_USE_TOPK_V2.override(False),
        mock.patch.dict(sys.modules, {"sgl_kernel": fake_sgl_kernel}),
    ):
        out = DSATopKBackend.SGL_KERNEL.topk_transform(
            logits=logits,
            lengths=lengths,
            topk=4,
            topk_transform_method=TopkTransformMethod.PAGED,
            attn_metadata=attn_md,
            cu_seqlens_q_topk=attn_md.cu_seqlens_q,
            row_slice=row_slice,
        )
    assert out.shape == (2, 4)
    assert torch.equal(captured["pt"], page_table_1[2:4])
    assert torch.equal(captured["cu"], torch.arange(3, dtype=torch.int32))


def _make_eager_metadata_stub(
    *,
    max_kv_len: int,
    req_to_token: torch.Tensor,
    topk_backend: DSATopKBackend = DSATopKBackend.SGL_KERNEL,
    attn_dp_size: int = 1,
    spec_draft_tokens: int = 4,
    device: str = "cpu",
) -> DeepseekSparseAttnBackend:
    b = _make_stub_dsa_backend(
        spec_draft_tokens=spec_draft_tokens,
        topk_backend=topk_backend,
        physical_page_size=64,
        context_len=max_kv_len,
    )
    b.device = device
    b.attn_dp_size = attn_dp_size
    b.req_to_token = req_to_token
    b.req_to_token_pool = SimpleNamespace(
        req_to_token=req_to_token, row_width=max_kv_len
    )
    b.runner_ids = None
    b._kv_shard_pool = None
    b.use_mha = False
    b.dsa_prefill_impl = "flashmla_sparse"
    b.dsa_decode_impl = "flashmla_sparse"
    b.dsa_shards_index_k = False
    b.set_dsa_prefill_impl = mock.MagicMock()
    b.get_topk_transform_method = mock.MagicMock(return_value=TopkTransformMethod.PAGED)
    b.get_device_int32_arange = lambda n: torch.arange(
        n, dtype=torch.int32, device=device
    )
    b._cal_indexer_k_start_end = mock.MagicMock(return_value=(None, None, None))
    b._prefill_shard_q_bounds = mock.MagicMock(return_value={})
    b._build_topk_v2_plan = mock.MagicMock(return_value=None)
    b._dcp_topk_length_buffer = mock.MagicMock(return_value=None)
    b._init_kpool_metadata = lambda md, *args, **kwargs: md
    b.init_kernel_metadata = mock.MagicMock()
    return b


@pytest.mark.parametrize(
    ("forward_mode", "topk_backend", "attn_dp_size", "seq_lens_cpu_present"),
    [
        (ForwardMode.DRAFT_EXTEND_V2, DSATopKBackend.SGL_KERNEL, 1, False),
        (ForwardMode.TARGET_VERIFY, DSATopKBackend.SGL_KERNEL, 1, False),
        (ForwardMode.DECODE, DSATopKBackend.SGL_KERNEL, 1, False),
        (ForwardMode.DRAFT_EXTEND_V2, DSATopKBackend.FLASHINFER, 1, False),
        (ForwardMode.DRAFT_EXTEND_V2, DSATopKBackend.SGL_KERNEL, 8, False),
        (ForwardMode.DRAFT_EXTEND_V2, DSATopKBackend.SGL_KERNEL, 1, True),
    ],
)
def test_eager_init_forward_metadata_drops_wide_or_slices_page_table(
    forward_mode, topk_backend, attn_dp_size, seq_lens_cpu_present
):
    bs = 4
    draft_tokens = 4
    max_kv_len = 4096
    req_to_token = (
        torch.arange(bs * max_kv_len, dtype=torch.int32).view(bs, max_kv_len) * 1
    )
    seq_lens = torch.tensor([128, 256, 300, 192], dtype=torch.int32)
    fb = SimpleNamespace(
        batch_size=bs,
        forward_mode=forward_mode,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.clone() if seq_lens_cpu_present else None,
        seq_lens_sum=int(seq_lens.sum().item()),
        req_pool_indices=torch.tensor([3, 1, 0, 2], dtype=torch.int64),
        extend_seq_lens=torch.full((bs,), draft_tokens, dtype=torch.int32),
        extend_seq_lens_cpu=[draft_tokens] * bs,
        extend_num_tokens=bs * draft_tokens,
    )
    backend = _make_eager_metadata_stub(
        max_kv_len=max_kv_len,
        req_to_token=req_to_token,
        topk_backend=topk_backend,
        attn_dp_size=attn_dp_size,
        spec_draft_tokens=draft_tokens,
    )
    with (
        envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend._EAGER_PAGE_TABLE_SYNC_THRESHOLD_BYTES",
            32 << 10,
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.is_cuda", return_value=True
        ),
        mock.patch("sglang.srt.layers.attention.dsa_backend._is_hip", False),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.seqlens_expand_triton",
            side_effect=lambda ext, cache, total, max_ext: cache.repeat_interleave(
                max_ext
            ),
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs_, sms: torch.zeros((4, 2), dtype=torch.int32),
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_num_sms", return_value=3
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.dsa_loop.window_write_ids",
            return_value=None,
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.pad_dsa_cache_seqlens",
            side_effect=lambda _fb, seqlens: seqlens,
        ),
    ):
        backend.init_forward_metadata(fb)

    md = backend.forward_metadata
    repeats = draft_tokens if forward_mode != ForwardMode.DECODE else 1
    draft_num = draft_tokens if forward_mode == ForwardMode.TARGET_VERIFY else 0
    if (
        attn_dp_size > 1
        and not seq_lens_cpu_present
        and topk_backend == DSATopKBackend.SGL_KERNEL
    ):
        expected_width = max_kv_len
    else:
        expected_width = 300 + draft_num
    expected_pages = (expected_width + 63) // 64
    ref_pt = req_to_token[fb.req_pool_indices, :expected_width]
    if repeats > 1:
        ref_pt = ref_pt.repeat_interleave(repeats, dim=0)
    ref_real = backend._transform_table_1_to_real(ref_pt)

    assert md.max_seq_len_k == expected_width
    assert md.real_page_table.shape == (bs * repeats, expected_pages)
    assert torch.equal(md.real_page_table, ref_real)
    if topk_backend == DSATopKBackend.SGL_KERNEL:
        assert md.page_table_1 is None
    else:
        assert md.page_table_1 is not None
        assert md.page_table_1.shape == (bs * repeats, expected_width)
        assert torch.equal(md.page_table_1, ref_pt)


def test_eager_max_seqlen_k_1m_boundary_and_capture_guard():
    static_1m = 1_048_576
    fb_at_1m = SimpleNamespace(
        seq_lens=torch.tensor([static_1m], dtype=torch.int32),
        seq_lens_cpu=None,
    )
    assert (
        _eager_max_seqlen_k(fb_at_1m, 4, static_1m, allow_device_sync=True) == static_1m
    )

    fb_short = SimpleNamespace(
        seq_lens=torch.tensor([1024], dtype=torch.int32),
        seq_lens_cpu=None,
    )
    assert _eager_max_seqlen_k(fb_short, 0, static_1m, allow_device_sync=True) == 1024
    assert (
        _eager_max_seqlen_k(fb_short, 0, static_1m, allow_device_sync=False)
        == static_1m
    )

    fb_empty = SimpleNamespace(
        seq_lens=torch.empty((0,), dtype=torch.int32),
        seq_lens_cpu=None,
    )
    assert _eager_max_seqlen_k(fb_empty, 4, static_1m, allow_device_sync=True) == 5

    # Capturing CUDA stream must never sync to host.
    class _FakeCudaTensor:
        is_cuda = True

        def numel(self):
            return 1

        def max(self):
            raise AssertionError("must not read GPU max during CUDA graph capture")

    fb_cap = SimpleNamespace(seq_lens=_FakeCudaTensor(), seq_lens_cpu=None)
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        assert (
            _eager_max_seqlen_k(fb_cap, 0, static_1m, allow_device_sync=True)
            == static_1m
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_eager_draft_extend_v2_1m_gpu_peak_memory_and_graph_replay():
    device = "cuda:0"
    bs = 128
    draft_tokens = 4
    max_kv_len = 1_048_576
    req_to_token = torch.zeros((bs, max_kv_len), dtype=torch.int32, device=device)
    req_to_token[:, ::64] = (
        torch.arange(max_kv_len // 64, dtype=torch.int32, device=device) * 64
    )
    seq_lens = torch.full((bs,), 1050, dtype=torch.int32, device=device)
    fb = SimpleNamespace(
        batch_size=bs,
        forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        seq_lens=seq_lens,
        seq_lens_cpu=None,
        seq_lens_sum=bs * 1050,
        req_pool_indices=torch.arange(bs, dtype=torch.int64, device=device),
        extend_seq_lens=torch.full(
            (bs,), draft_tokens, dtype=torch.int32, device=device
        ),
        extend_seq_lens_cpu=[draft_tokens] * bs,
        extend_num_tokens=bs * draft_tokens,
    )
    backend = _make_eager_metadata_stub(
        max_kv_len=max_kv_len,
        req_to_token=req_to_token,
        topk_backend=DSATopKBackend.SGL_KERNEL,
        attn_dp_size=1,
        spec_draft_tokens=draft_tokens,
        device=device,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    with (
        envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs_, sms: torch.zeros(
                (sms + 1, 2), dtype=torch.int32, device=device
            ),
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_num_sms", return_value=132
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.dsa_loop.window_write_ids",
            return_value=None,
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.pad_dsa_cache_seqlens",
            side_effect=lambda _fb, seqlens: seqlens,
        ),
    ):
        backend.init_forward_metadata(fb)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - mem_before
    md = backend.forward_metadata
    assert md.page_table_1 is None
    assert md.max_seq_len_k == 1050
    assert md.real_page_table.shape == (bs * draft_tokens, (1050 + 63) // 64)
    # Without the fix, repeat_interleave allocates 2.00 GiB + 512 MiB gather.
    assert peak_delta < (32 << 20), f"Unexpected peak memory delta: {peak_delta} bytes"

    # 1M boundary with static width (DP>1, zero D2H sync) still drops wide table.
    backend.attn_dp_size = 8
    torch.cuda.reset_peak_memory_stats()
    mem_before_1m = torch.cuda.memory_allocated()
    with (
        envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs_, sms: torch.zeros(
                (sms + 1, 2), dtype=torch.int32, device=device
            ),
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.resolve_num_sms", return_value=132
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.dsa_loop.window_write_ids",
            return_value=None,
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa_backend.pad_dsa_cache_seqlens",
            side_effect=lambda _fb, seqlens: seqlens,
        ),
    ):
        backend.init_forward_metadata(fb)
    torch.cuda.synchronize()
    peak_delta_1m = torch.cuda.max_memory_allocated() - mem_before_1m
    assert backend.forward_metadata.page_table_1 is None
    assert backend.forward_metadata.real_page_table.shape == (
        bs * draft_tokens,
        max_kv_len // 64,
    )
    assert peak_delta_1m < (128 << 20), (
        f"1M boundary peak delta too high: {peak_delta_1m}"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
