import gc
import sys
import unittest
import weakref
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.indexer import (
    C4IndexerBackendMixin,
    topk_transform_pytorch_vectorized,
)
from sglang.srt.layers.attention.dsv4.metadata import (
    PagedIndexerMetadata,
    iter_row_chunks,
    plan_indexer_row_chunks,
)
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsv4.indexer"
_METADATA = "sglang.srt.layers.attention.dsv4.metadata"

# issue #35201: 372K raw tokens -> 92992 c4 columns, padded to 93184 by DeepGEMM.
_ISSUE_C4_COLS = 92992
_ISSUE_ALIGNED_COLS = 93184


class TestDSV4NonPagedIndexer(CustomTestCase):
    def _is_eligible(self, **overrides):
        backend = SimpleNamespace(hisparse_coordinator=None)
        c4_indexer = SimpleNamespace(use_fp4_indexer=overrides.get("fp4", False))
        forward_batch = SimpleNamespace(
            forward_mode=overrides.get("mode", ForwardMode.EXTEND),
            _original_forward_mode=overrides.get("original_mode"),
            tbo_parent_token_range=overrides.get("tbo"),
            batch_size=overrides.get("batch_size", 1),
        )
        metadata = SimpleNamespace(
            use_prefill_cuda_graph=overrides.get("prefill_graph", False)
        )
        with (
            envs.SGLANG_OPT_USE_TILELANG_INDEXER.override(False),
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(False),
            patch(f"{_INDEXER}.is_cuda", return_value=overrides.get("cuda", True)),
            patch(f"{_INDEXER}.is_hip", return_value=overrides.get("hip", False)),
            get_parallel().override(attn_cp_size=1),
            patch(
                f"{_INDEXER}.is_in_tc_piecewise_cuda_graph",
                return_value=overrides.get("piecewise_graph", False),
            ),
            patch(f"{_INDEXER}.is_in_breakable_cuda_graph", return_value=False),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            return C4IndexerBackendMixin._can_use_nonpaged_indexer(
                backend,
                c4_indexer=c4_indexer,
                forward_batch=forward_batch,
                indexer_metadata=metadata,
            )

    def test_eligibility_is_fail_closed(self):
        self.assertTrue(self._is_eligible())
        for case in (
            {"cuda": False},
            {"hip": True},
            {"mode": ForwardMode.DECODE},
            {"original_mode": ForwardMode.DECODE},
            {"batch_size": 2},
            {"batch_size": 20_000},
            {"tbo": (1, 2)},
            {"prefill_graph": True},
            {"piecewise_graph": True},
            {"fp4": True},
        ):
            with self.subTest(case=case):
                self.assertFalse(self._is_eligible(**case))

    def test_extreme_plan_metadata_is_bounded_and_fail_closed(self):
        backend = SimpleNamespace(_can_use_nonpaged_indexer=lambda **_: True)
        backend.dsa_topk_backend = SimpleNamespace(is_sgl_kernel=lambda: True)
        c4_indexer = SimpleNamespace(use_fp4_indexer=False, index_topk=512)
        query_rows = 4
        batch = SimpleNamespace(
            seq_lens=torch.tensor([500_000], dtype=torch.int32),
            seq_lens_cpu=[500_000],
            extend_seq_lens_cpu=[query_rows],
            extend_seq_lens=torch.tensor([query_rows], dtype=torch.int32),
            extend_start_loc=torch.tensor([0], dtype=torch.int32),
            extend_num_tokens=query_rows,
        )
        metadata = SimpleNamespace(
            nonpaged_plan=None, compressed_page_size=64, mqa_logits_budget_bytes=None
        )
        page_table = torch.zeros((query_rows, 1), dtype=torch.int32)
        c4_seq_lens = torch.tensor(
            [124_997, 124_998, 124_999, 125_000], dtype=torch.int32
        )

        def build_plan():
            return C4IndexerBackendMixin._get_nonpaged_indexer_plan(
                backend,
                c4_indexer=c4_indexer,
                forward_batch=batch,
                indexer_metadata=metadata,
                page_table=page_table,
                c4_seq_lens=c4_seq_lens,
                query_rows=query_rows,
            )

        threshold = envs.SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS
        with threshold.override(query_rows):
            plan = build_plan()
        self.assertEqual(plan.seq_len_sum, 125_000)
        self.assertEqual(plan.max_seq_len, 125_000)
        self.assertEqual(plan.max_seqlen_k, 125_056)

        metadata.nonpaged_plan = None
        batch.seq_lens = torch.tensor([500_000, 200], dtype=torch.int32)
        batch.seq_lens_cpu = [500_000, 200]
        batch.extend_seq_lens_cpu = [2, 2]
        batch.extend_seq_lens = torch.tensor([2, 2], dtype=torch.int32)
        batch.extend_start_loc = torch.tensor([0, 2], dtype=torch.int32)
        with threshold.override(query_rows):
            self.assertIsNone(build_plan())


class TestMqaLogitsBudgetArithmetic(CustomTestCase):
    def test_rows_per_chunk_keeps_one_chunk_inside_budget(self):
        row_bytes = mqa_logits_row_bytes(_ISSUE_C4_COLS)
        budget = 512 << 20
        # 4096 rows x 93184 cols x 4 B = 1.42 GiB > 512 MiB: must slice.
        rows = mqa_logits_rows_per_chunk(
            num_rows=4096, row_bytes=row_bytes, budget_bytes=budget
        )
        self.assertIsNotNone(rows)
        self.assertLess(rows, 4096)
        self.assertLessEqual(rows * row_bytes, budget)
        # The whole matrix fits: single call.
        self.assertIsNone(
            mqa_logits_rows_per_chunk(
                num_rows=64, row_bytes=row_bytes, budget_bytes=budget
            )
        )
        # A tight budget never yields a chunk larger than the budget, even when
        # that means fewer rows than a full page of queries.
        tight = 64 << 20
        rows = mqa_logits_rows_per_chunk(
            num_rows=4096, row_bytes=row_bytes, budget_bytes=tight
        )
        self.assertEqual(rows, tight // row_bytes)
        self.assertLessEqual(rows * row_bytes, tight)
        # Few query rows still chunk when they do not fit.
        self.assertEqual(
            mqa_logits_rows_per_chunk(
                num_rows=100, row_bytes=row_bytes, budget_bytes=40 * row_bytes
            ),
            40,
        )
        # A budget below one row degrades to single-row chunks, never None.
        self.assertEqual(
            mqa_logits_rows_per_chunk(
                num_rows=4096, row_bytes=row_bytes, budget_bytes=1
            ),
            1,
        )

    def test_plan_combines_sm120_cap_with_budget(self):
        budget = 512 << 20
        by_budget = mqa_logits_rows_per_chunk(
            num_rows=8192,
            row_bytes=mqa_logits_row_bytes(_ISSUE_C4_COLS),
            budget_bytes=budget,
        )
        cases = (
            # (num_rows, num_cols, budget_bytes, sm120_row_cap) -> rows_per_chunk
            ((8192, 1024, None, None), None),
            ((8192, 1024, None, 4096), 4096),
            ((4096, 1024, None, 4096), None),
            ((8192, _ISSUE_C4_COLS, budget, None), by_budget),
            ((8192, _ISSUE_C4_COLS, budget, 4096), min(4096, by_budget)),
        )
        for (num_rows, num_cols, budget_bytes, cap), expected in cases:
            with self.subTest(num_rows=num_rows, num_cols=num_cols, cap=cap):
                self.assertEqual(
                    plan_indexer_row_chunks(
                        num_rows=num_rows,
                        num_cols=num_cols,
                        budget_bytes=budget_bytes,
                        sm120_row_cap=cap,
                    ),
                    expected,
                )

    def test_iter_row_chunks_covers_rows_exactly_once(self):
        self.assertEqual(
            list(iter_row_chunks(num_rows=10, rows_per_chunk=4)),
            [slice(0, 4), slice(4, 8), slice(8, 10)],
        )
        self.assertEqual(
            list(iter_row_chunks(num_rows=10, rows_per_chunk=None)), [slice(0, 10)]
        )
        self.assertEqual(
            list(iter_row_chunks(num_rows=10, rows_per_chunk=64)), [slice(0, 10)]
        )


class TestPagedIndexerMetadataChunking(CustomTestCase):
    """The schedule list and the top-k plan list must be built over the exact
    row chunks the indexer loops over; a mismatch would silently score rows
    with another chunk's schedule."""

    def _build(
        self,
        *,
        num_rows: int,
        budget,
        use_topk_v2: bool,
        torch_fallback: bool = False,
        sm120: bool = False,
        hip: bool = False,
        budget_mock: Optional[MagicMock] = None,
        **kwargs,
    ):
        deep_gemm = SimpleNamespace(
            get_num_sms=MagicMock(return_value=1),
            get_paged_mqa_logits_metadata=MagicMock(
                side_effect=lambda c4, *_: torch.zeros((2, 2), dtype=torch.int32)
            ),
        )
        c4_seq_lens = torch.arange(1, num_rows + 1, dtype=torch.int32)
        page_table = torch.zeros(
            (num_rows, _ISSUE_ALIGNED_COLS // 64), dtype=torch.int32
        )
        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(torch_fallback),
            envs.SGLANG_OPT_USE_JIT_INDEXER_METADATA.override(False),
            patch(f"{_METADATA}.is_hip", return_value=hip),
            patch(f"{_METADATA}.is_xpu", return_value=False),
            patch(f"{_METADATA}._IS_SM120", sm120),
            patch.object(
                PagedIndexerMetadata,
                "_mqa_logits_budget",
                budget_mock or MagicMock(return_value=budget),
            ),
            patch(
                "sglang.kernels.ops.attention.dsv4.plan_topk_v2",
                side_effect=lambda seq_lens: seq_lens.new_zeros(
                    (seq_lens.shape[0] + 1, 2)
                ),
            ) as plan_topk_v2,
        ):
            metadata = PagedIndexerMetadata(
                page_size=256,
                compressed_page_size=64,
                page_table=page_table,
                compressed_seq_lens=c4_seq_lens,
                use_topk_v2=use_topk_v2,
                **kwargs,
            )
        return metadata, deep_gemm, plan_topk_v2

    def test_budget_splits_schedules_and_topk_plans_over_the_same_rows(self):
        num_rows, budget = 4096, 512 << 20
        metadata, deep_gemm, plan_topk_v2 = self._build(
            num_rows=num_rows, budget=budget, use_topk_v2=True
        )
        expected_rows = mqa_logits_rows_per_chunk(
            num_rows=num_rows,
            row_bytes=mqa_logits_row_bytes(_ISSUE_ALIGNED_COLS),
            budget_bytes=budget,
        )
        self.assertEqual(metadata.rows_per_chunk, expected_rows)
        self.assertEqual(metadata.mqa_logits_budget_bytes, budget)
        chunks = list(iter_row_chunks(num_rows=num_rows, rows_per_chunk=expected_rows))
        self.assertGreater(len(chunks), 1)

        self.assertIsInstance(metadata.deep_gemm_metadata, list)
        self.assertEqual(len(metadata.deep_gemm_metadata), len(chunks))
        metadata_chunks = metadata.row_chunks()
        self.assertEqual([rows for rows, _ in metadata_chunks], chunks)
        for (_, actual_plan), expected_plan in zip(
            metadata_chunks, metadata.deep_gemm_metadata
        ):
            self.assertIs(actual_plan, expected_plan)
        schedule_rows = [
            call.args[0]
            for call in deep_gemm.get_paged_mqa_logits_metadata.call_args_list
        ]
        torch.testing.assert_close(
            torch.cat(schedule_rows), metadata.compressed_seq_lens.unsqueeze(-1)
        )
        self.assertEqual(
            [r.shape[0] for r in schedule_rows], [c.stop - c.start for c in chunks]
        )

        self.assertEqual(len(metadata.topk_metadata_chunks), len(chunks))
        # First call is the full-batch plan; the rest are one per chunk.
        plan_rows = [call.args[0] for call in plan_topk_v2.call_args_list]
        torch.testing.assert_close(plan_rows[0], metadata.compressed_seq_lens)
        torch.testing.assert_close(
            torch.cat(plan_rows[1:]), metadata.compressed_seq_lens
        )
        self.assertEqual(
            [r.shape[0] for r in plan_rows[1:]], [c.stop - c.start for c in chunks]
        )

    def test_torch_low_ratio_selector_consumes_prepared_plans(self):
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
        from sglang.srt.layers.attention.dsv4.v41_indexer import selector

        topk = selector.TopKSelector(DSATopKBackend.TORCH)
        metadata, _, _ = self._build(
            num_rows=4,
            budget=None,
            use_topk_v2=topk.backend.should_use_topk_v2(),
            compress_ratio=2,
        )
        logits = torch.empty(4, 16)
        out = torch.empty(4, 8, dtype=torch.int32)
        with patch.object(selector, "topk_transform_paged_v2") as transform:
            topk.paged_from_metadata(logits, metadata, out)
            self.assertIs(transform.call_args.args[-1], metadata.topk_metadata)
            rows = slice(0, 2)
            with self.assertRaisesRegex(AssertionError, "missing top-k"):
                topk.paged_from_metadata(logits[rows], metadata, out, rows=rows)
            chunk_plan = torch.empty((3, 2), dtype=torch.int32)
            topk.paged_from_metadata(
                logits[rows], metadata, out, rows=rows, plan=chunk_plan
            )
            self.assertIs(transform.call_args.args[-1], chunk_plan)

    def test_varlen_schedules_take_per_row_lens_and_chunk_indices(self):
        num_rows, group = 4096, 2
        metadata, deep_gemm, _ = self._build(
            num_rows=num_rows,
            budget=512 << 20,
            use_topk_v2=False,
            rows_per_request=group,
            deep_gemm_varlen=True,
        )
        chunks = [rows for rows, _ in metadata.row_chunks()]
        self.assertGreater(len(chunks), 1)
        self.assertEqual(metadata.deep_gemm_indices.shape[0], metadata.rows_per_chunk)
        calls = deep_gemm.get_paged_mqa_logits_metadata.call_args_list
        for rows, call in zip(chunks, calls):
            lens, _block_kv, _num_sms, indices = call.args
            n = rows.stop - rows.start
            torch.testing.assert_close(
                lens, metadata.compressed_seq_lens[rows].view(-1, 1).int()
            )
            torch.testing.assert_close(
                indices, torch.arange(n, dtype=torch.int32) // group
            )
            torch.testing.assert_close(metadata.deep_gemm_indices[:n], indices)

    def test_no_budget_keeps_the_single_call_shape(self):
        metadata, deep_gemm, plan_topk_v2 = self._build(
            num_rows=4096, budget=None, use_topk_v2=True
        )
        self.assertIsNone(metadata.rows_per_chunk)
        self.assertIsNone(metadata.topk_metadata_chunks)
        self.assertIsInstance(metadata.deep_gemm_metadata, torch.Tensor)
        deep_gemm.get_paged_mqa_logits_metadata.assert_called_once()
        plan_topk_v2.assert_called_once()

    def test_torch_fallback_plans_rows_without_schedules(self):
        # SGLANG_FP8_PAGED_MQA_LOGITS_TORCH (set by default on SM120) builds no
        # DeepGEMM schedule, but the logits still need the budget's row chunks.
        num_rows, budget = 4096, 512 << 20
        metadata, deep_gemm, plan_topk_v2 = self._build(
            num_rows=num_rows, budget=budget, use_topk_v2=True, torch_fallback=True
        )
        expected_rows = mqa_logits_rows_per_chunk(
            num_rows=num_rows,
            row_bytes=mqa_logits_row_bytes(_ISSUE_ALIGNED_COLS),
            budget_bytes=budget,
        )
        chunks = list(iter_row_chunks(num_rows=num_rows, rows_per_chunk=expected_rows))
        self.assertGreater(len(chunks), 1)
        self.assertIsNone(metadata.deep_gemm_metadata)
        deep_gemm.get_paged_mqa_logits_metadata.assert_not_called()
        self.assertEqual(metadata.rows_per_chunk, expected_rows)
        self.assertEqual(metadata.mqa_logits_budget_bytes, budget)
        self.assertEqual(metadata.row_chunks(), [(rows, None) for rows in chunks])
        self.assertEqual(len(metadata.topk_metadata_chunks), len(chunks))
        plan_rows = [call.args[0] for call in plan_topk_v2.call_args_list]
        self.assertEqual(
            [r.shape[0] for r in plan_rows[1:]], [c.stop - c.start for c in chunks]
        )

    def test_torch_fallback_takes_the_sm120_row_cap(self):
        num_rows = 5000
        metadata, deep_gemm, _ = self._build(
            num_rows=num_rows,
            budget=None,
            use_topk_v2=False,
            torch_fallback=True,
            sm120=True,
        )
        self.assertIsNone(metadata.deep_gemm_metadata)
        deep_gemm.get_paged_mqa_logits_metadata.assert_not_called()
        self.assertEqual(metadata.rows_per_chunk, 4096)
        self.assertEqual(
            [rows for rows, _ in metadata.row_chunks()],
            [slice(0, 4096), slice(4096, num_rows)],
        )

    def test_hip_without_deep_gemm_metadata_keeps_the_single_call(self):
        budget = MagicMock(return_value=512 << 20)
        metadata, deep_gemm, _ = self._build(
            num_rows=4096,
            budget=None,
            use_topk_v2=False,
            hip=True,
            budget_mock=budget,
        )
        self.assertIsNone(metadata.deep_gemm_metadata)
        self.assertIsNone(metadata.rows_per_chunk)
        self.assertIsNone(metadata.mqa_logits_budget_bytes)
        budget.assert_not_called()
        deep_gemm.get_paged_mqa_logits_metadata.assert_not_called()


class TestPagedIndexerRowChunkLoop(CustomTestCase):
    """The paged C4 indexer scores the metadata's row chunks one call at a time,
    also when the kernel takes no DeepGEMM schedule (TileLang, torch), and
    selects the same pages as one call over all rows."""

    NUM_ROWS, COLS, TOPK, PAGE = 5, 512, 32, 64

    def _select(self, *, row_cap: int):
        """The selected pages and the rows of each scoring call, on SM120 with
        the torch kernel and at most ``row_cap`` rows a call."""
        generator = torch.Generator().manual_seed(0)
        scores = torch.randn(self.NUM_ROWS, self.COLS, generator=generator)
        # One row is shorter than the top-k.
        c4_seq_lens = torch.tensor([20, 100, 300, 400, 512], dtype=torch.int32)
        page_table = torch.randint(
            0,
            4096,
            (self.NUM_ROWS, self.COLS // self.PAGE),
            dtype=torch.int32,
            generator=generator,
        )
        page_indices = torch.full((self.NUM_ROWS, self.TOPK), -1, dtype=torch.int32)
        rows_per_call = []

        def score(q, kv, weights, seq_lens, pages, schedule, *_):
            # Each query carries its row number, so a row scores the same in any call.
            rows = q.flatten(1)[:, 0].long()
            self.assertIsNone(schedule)
            torch.testing.assert_close(seq_lens, c4_seq_lens[rows])
            torch.testing.assert_close(pages, page_table[rows])
            rows_per_call.append(len(rows))
            return scores[rows]

        backend = C4IndexerBackendMixin()
        backend.dsa_topk_backend = DSATopKBackend.TORCH
        backend.hisparse_coordinator = None
        backend.token_to_kv_pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer_id: torch.zeros(
                (3, 64 * 132), dtype=torch.uint8
            )
        )
        queries = torch.arange(self.NUM_ROWS, dtype=torch.float32)
        backend._forward_prepare_normal = lambda *_, **__: (
            queries[:, None, None].expand(-1, 2, 128),
            torch.ones((self.NUM_ROWS, 2, 1)),
        )
        backend._get_nonpaged_indexer_plan = lambda **_: None
        with (
            envs.SGLANG_OPT_USE_TILELANG_INDEXER.override(False),
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True),
            patch(f"{_METADATA}.is_hip", return_value=False),
            patch(f"{_METADATA}.is_xpu", return_value=False),
            patch(f"{_METADATA}._IS_SM120", True),
            patch(f"{_METADATA}._SM120_INDEXER_M_CHUNK", row_cap),
            patch.object(PagedIndexerMetadata, "_mqa_logits_budget", return_value=None),
            patch(f"{_INDEXER}.is_hip", return_value=False),
            patch(f"{_INDEXER}.get_global_indexer_capturer", return_value=None),
            patch(
                f"{_INDEXER}.get_platform",
                return_value=SimpleNamespace(is_sm120=True),
            ),
            patch(f"{_INDEXER}.fp8_paged_mqa_logits_torch_sm120", score),
        ):
            backend.forward_metadata = SimpleNamespace(
                indexer_metadata=PagedIndexerMetadata(
                    page_size=4 * self.PAGE,
                    compressed_page_size=self.PAGE,
                    page_table=page_table,
                    compressed_seq_lens=c4_seq_lens,
                    use_topk_v2=False,
                ),
                core_metadata=SimpleNamespace(
                    positions=torch.arange(self.NUM_ROWS, dtype=torch.int64),
                    page_table=page_table,
                    c4_sparse_page_indices=page_indices,
                    c4_sparse_raw_indices=None,
                ),
            )
            backend.forward_c4_indexer(
                x=torch.empty((self.NUM_ROWS, 1)),
                q_lora=torch.empty((self.NUM_ROWS, 1)),
                c4_indexer=SimpleNamespace(use_fp4_indexer=False, layer_id=0),
                forward_batch=SimpleNamespace(forward_mode=ForwardMode.EXTEND),
            )
        return page_indices, rows_per_call

    def test_row_chunks_bound_each_call_and_select_the_same_pages(self):
        whole, whole_calls = self._select(row_cap=self.NUM_ROWS)
        chunked, chunked_calls = self._select(row_cap=2)
        self.assertEqual(whole_calls, [5])
        self.assertEqual(chunked_calls, [2, 2, 1])
        self.assertEqual((whole >= 0).sum(dim=1).tolist(), [20, 32, 32, 32, 32])
        self.assertTrue(torch.equal(chunked, whole))


class TestChunkedTopKMatchesUnchunked(CustomTestCase):
    """Each row's top-k depends only on its own logits row, sequence length and
    page-table row, so scoring the batch in row chunks must select the same
    pages as one pass. This is the property the chunk loop relies on."""

    def test_row_chunks_select_the_same_pages(self):
        torch.manual_seed(0)
        rows, width, topk, page_size = 37, 2048, 64, 64
        logits = torch.randn(rows, width, dtype=torch.float32)
        seq_lens = torch.randint(1, width, (rows,), dtype=torch.int32)
        page_table = torch.randint(
            0, 4096, (rows, width // page_size), dtype=torch.int32
        )

        def run(rows_per_chunk):
            out = torch.full((rows, topk), -1, dtype=torch.int32)
            for rows_slice in iter_row_chunks(
                num_rows=rows, rows_per_chunk=rows_per_chunk
            ):
                topk_transform_pytorch_vectorized(
                    logits[rows_slice],
                    seq_lens[rows_slice],
                    page_table[rows_slice],
                    out[rows_slice],
                    page_size,
                    None,
                )
            # Unsorted top-k: compare the selected sets row by row.
            return out.sort(dim=1).values

        expected = run(None)
        for rows_per_chunk in (1, 7, 16, rows - 1):
            with self.subTest(rows_per_chunk=rows_per_chunk):
                self.assertTrue(torch.equal(run(rows_per_chunk), expected))


class TestTopKHelperTensorsStayBounded(CustomTestCase):
    """The torch top-k fallback sees a new logits width almost every eager step,
    since the width follows the longest sequence. Helper tensors it keeps across
    calls must stay bounded by the longest width, not grow with every width seen."""

    def test_retained_helpers_stay_within_a_few_times_the_longest_width(self):
        real_arange = torch.arange
        created = []

        def arange(*args, **kwargs):
            tensor = real_arange(*args, **kwargs)
            created.append(weakref.ref(tensor))
            return tensor

        topk, page_size, rows = 64, 64, 2
        widths = range(page_size, 400 * page_size + 1, page_size)
        with patch.object(torch, "arange", arange):
            for width in widths:
                topk_transform_pytorch_vectorized(
                    torch.randn(rows, width),
                    torch.full((rows,), width, dtype=torch.int32),
                    torch.zeros((rows, width // page_size), dtype=torch.int32),
                    torch.empty((rows, topk), dtype=torch.int32),
                    page_size,
                    None,
                )
        gc.collect()
        retained = sum(t.numel() for ref in created if (t := ref()) is not None)
        self.assertLessEqual(retained, 4 * (max(widths) + topk + rows))


class TestGroupedVerifyRows(CustomTestCase):
    """Static verify rows reach the paged logits kernel as one request per block."""

    def _args(self, rows_per_request, rows=slice(None), indices=None):
        from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
            DeepGEMMDecodeData,
        )

        requests, block, heads, pages = 3, 6, 2, 4
        num_rows = requests * block
        lens = torch.arange(num_rows, dtype=torch.int32) + 100
        table = torch.arange(requests * pages, dtype=torch.int32).view(requests, pages)
        metadata = SimpleNamespace(
            compressed_seq_lens=lens,
            page_table=table.repeat_interleave(block, dim=0),
            rows_per_request=rows_per_request,
            deep_gemm_indices=indices,
        )
        data = DeepGEMMDecodeData(
            q_fp4=torch.arange(num_rows * heads * 64, dtype=torch.int8).view(
                num_rows, 1, heads, 64
            ),
            q_sf=torch.arange(num_rows * heads, dtype=torch.int32).view(
                num_rows, 1, heads
            ),
            weights=torch.zeros((num_rows, heads), dtype=torch.float32),
            k_cache=torch.zeros((1, 64, 1, 68), dtype=torch.uint8),
        )
        return data, metadata, table, data.paged_logits_args(metadata, rows)

    def test_one_row_per_request_keeps_the_per_row_layout(self):
        data, metadata, _table, ((q, sf), lens, table, indices) = self._args(1)
        self.assertIsNone(indices)
        self.assertTrue(torch.equal(q, data.q_fp4))
        self.assertTrue(torch.equal(sf, data.q_sf))
        self.assertTrue(torch.equal(lens, metadata.compressed_seq_lens))
        self.assertTrue(torch.equal(table, metadata.page_table))

    def test_block_rows_become_one_request(self):
        data, metadata, per_request_table, ((q, sf), lens, table, indices) = self._args(
            6
        )
        self.assertEqual(tuple(q.shape), (3, 6, 2, 64))
        self.assertEqual(tuple(sf.shape), (3, 6, 2))
        self.assertTrue(torch.equal(q.reshape(-1, 1, 2, 64), data.q_fp4))
        self.assertTrue(torch.equal(lens, metadata.compressed_seq_lens.view(3, 6)))
        self.assertEqual(tuple(table.shape), (3, 4))
        self.assertTrue(torch.equal(table, per_request_table))
        self.assertEqual(table.stride(1), 1)

    def test_varlen_indices_keep_the_per_row_layout(self):
        request_ids = torch.arange(12, dtype=torch.int32) // 6
        data, metadata, _table, ((q, sf), lens, table, indices) = self._args(
            6, slice(6, 18), request_ids
        )
        self.assertTrue(torch.equal(indices, request_ids))
        self.assertTrue(torch.equal(q, data.q_fp4[6:18]))
        self.assertTrue(torch.equal(sf, data.q_sf[6:18]))
        self.assertTrue(torch.equal(lens, metadata.compressed_seq_lens[6:18]))
        self.assertTrue(torch.equal(table, metadata.page_table[6:18]))

    def test_row_chunk_groups_its_own_rows(self):
        data, metadata, per_request_table, ((q, sf), lens, table, indices) = self._args(
            6, slice(6, 18)
        )
        self.assertEqual(tuple(q.shape), (2, 6, 2, 64))
        self.assertTrue(torch.equal(q.reshape(-1, 1, 2, 64), data.q_fp4[6:18]))
        self.assertTrue(
            torch.equal(lens, metadata.compressed_seq_lens[6:18].view(2, 6))
        )
        self.assertTrue(torch.equal(table, per_request_table[1:]))


if __name__ == "__main__":
    unittest.main()
