import gc
import sys
import unittest
import weakref
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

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
from sglang.srt.layers.attention.dsv4.v41_indexer import TopKSelector
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsv4.indexer"
_METADATA = "sglang.srt.layers.attention.dsv4.metadata"

# issue #35201: 372K raw tokens -> 92992 c4 columns, padded to 93184 by DeepGEMM.
_ISSUE_C4_COLS = 92992
_ISSUE_ALIGNED_COLS = 93184


class TestDSV41FlashInferTopK(CustomTestCase):
    @staticmethod
    def _fake_flashinfer():
        def top_k(input, k, **kwargs):
            values, indices = torch.topk(input, k, dim=-1)
            if kwargs["sorted"]:
                return values, indices
            # Ascending, so a caller that needs descending order has to sort.
            return values.flip(-1), indices.flip(-1)

        def page_table_transform(input, table, lengths, k, **kwargs):
            kwargs["out"].fill_(0)
            if kwargs["out_raw_indices"] is not None:
                kwargs["out_raw_indices"].fill_(0)
            return kwargs["out"]

        return SimpleNamespace(
            top_k=MagicMock(side_effect=top_k),
            top_k_page_table_transform=MagicMock(side_effect=page_table_transform),
        )

    def test_flashinfer_modes_reach_every_selection(self):
        """Every V4.1 selection hands FlashInfer the deterministic and tie-break
        modes, the graph-safe path and its page size (a zero page spanning the row
        for plain positions), never asks top_k to sort, which its graph-safe CUB
        path cannot, and SGLANG_DSA_FUSE_TOPK picks the fused page-table transform
        over top_k plus a torch translation."""
        scores = torch.randn(2, 96)
        lens = torch.tensor([40, 96], dtype=torch.int32)
        metadata = SimpleNamespace(
            compressed_seq_lens=lens,
            page_table=torch.tensor([[3, 4], [5, 6]], dtype=torch.int32),
            compressed_page_size=64,
            use_topk_v2=False,
            topk_metadata=None,
        )
        blocks = torch.arange(24, dtype=torch.int32).view(2, 12)
        modes = {"deterministic": True, "tie_break": 2, "dsa_graph_safe": True}
        for fuse_topk in (False, True):
            with self.subTest(fuse_topk=fuse_topk):
                flashinfer = self._fake_flashinfer()
                with (
                    patch.dict(sys.modules, {"flashinfer": flashinfer}),
                    envs.SGLANG_DSA_FUSE_TOPK.override(fuse_topk),
                    envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.override(True),
                    envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override("large"),
                ):
                    selector = TopKSelector(DSATopKBackend.FLASHINFER)
                    out = torch.empty((2, 4), dtype=torch.int32)
                    selector.dense(scores, 4)
                    values, indices = selector.dense(scores, 4, sorted=True)
                    selector.ragged(scores, lens, out=out, offsets=lens)
                    selector.raw(scores, lens, out=out, plan=None)
                    selector.paged_from_metadata(scores, metadata, out)
                    selector.sparse(
                        scores, lens, [(blocks, out), (blocks, torch.empty_like(out))]
                    )
                self.assertTrue(torch.equal(values, values.sort(-1, True).values))
                self.assertTrue(torch.equal(values, scores.gather(1, indices)))
                self.assertEqual(
                    [call.kwargs["sorted"] for call in flashinfer.top_k.call_args_list],
                    [False] * flashinfer.top_k.call_count,
                )
                transform = flashinfer.top_k_page_table_transform
                if not fuse_topk:
                    transform.assert_not_called()
                    self.assertEqual(flashinfer.top_k.call_count, 6)
                    for call in flashinfer.top_k.call_args_list:
                        self.assertLessEqual(modes.items(), call.kwargs.items())
                    continue
                self.assertEqual(flashinfer.top_k.call_count, 2)
                page_sizes = [
                    call.kwargs["page_size"] for call in transform.call_args_list
                ]
                self.assertEqual(page_sizes, [128, 128, 64, 8])
                for mock in (flashinfer.top_k, transform):
                    for call in mock.call_args_list:
                        self.assertLessEqual(modes.items(), call.kwargs.items())

    def test_unfused_selections_hold_no_per_width_state(self):
        """Prefill score widths change with every batch, so the torch and unfused
        FlashInfer selections must free the index ranges they build per width; V4's
        own transform keeps one per width in a module-global cache never freed."""
        arange = torch.arange
        built = []

        def tracked_arange(*args, **kwargs):
            tensor = arange(*args, **kwargs)
            built.append(weakref.ref(tensor))
            return tensor

        for topk_backend in (DSATopKBackend.TORCH, DSATopKBackend.FLASHINFER):
            with (
                self.subTest(topk_backend=topk_backend),
                patch.dict(sys.modules, {"flashinfer": self._fake_flashinfer()}),
                envs.SGLANG_DSA_FUSE_TOPK.override(False),
                patch.object(torch, "arange", tracked_arange),
            ):
                selector = TopKSelector(topk_backend)
                for width in (96, 200, 333):
                    scores = torch.randn(3, width)
                    lens = torch.tensor([width, width // 2, 1], dtype=torch.int32)
                    metadata = SimpleNamespace(
                        compressed_seq_lens=lens,
                        page_table=arange(18, dtype=torch.int32).view(3, 6),
                        compressed_page_size=64,
                    )
                    out = torch.empty((3, 4), dtype=torch.int32)
                    selector.raw(scores, lens, out=out, plan=None)
                    selector.paged_from_metadata(scores, metadata, out)
        gc.collect()
        self.assertTrue(built)
        self.assertEqual([ref for ref in built if ref() is not None], [])

    def test_flashinfer_dense_blocks_publish_ascending_ids(self):
        """Dense-block consumers lay out candidate columns in published order and
        FlashInfer breaks ties by column, so every dense-block publish path hands
        out ascending block ids (-1 last) under FlashInfer, and the selected order
        otherwise."""
        from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks as mod
        from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
            ChunkScores,
            DecodeScores,
            RequestScores,
        )

        unsorted = torch.tensor([[5, -1, 1, 3], [2, 0, -1, -1]], dtype=torch.int32)
        ascending = torch.tensor([[1, 3, 5, -1], [0, 2, -1, -1]], dtype=torch.int32)
        scores = torch.randn(2, 48)
        lens = torch.tensor([48, 20])
        decode = DecodeScores(
            bs=2, lmax=48, lens=lens, slots=torch.zeros(2, 48), scores=scores
        )
        request = RequestScores(
            lc=48,
            k=4,
            columns=torch.arange(48),
            tok=torch.arange(2),
            lens=lens,
            slots=torch.arange(48),
        )
        chunk = ChunkScores(
            rows=slice(0, 2), tok=torch.arange(2), lens=lens, scores=scores
        )
        inputs = MagicMock(positions=torch.zeros(2), rows_per_request=[2])
        flashinfer = self._fake_flashinfer()
        for topk_backend, expected in (
            (DSATopKBackend.SGL_KERNEL, unsorted),
            (DSATopKBackend.FLASHINFER, ascending),
        ):
            backend = mod.DenseBlocksBackend(
                token_to_kv_pool=MagicMock(),
                req_to_token=None,
                candidate_topk_blocks=4,
                candidate_block_size=8,
                use_deep_gemm_publish=True,
                use_deep_gemm_consume=True,
                selector=TopKSelector(topk_backend),
            )
            ids = MagicMock(side_effect=lambda *args, **kwargs: unsorted.clone())
            with (
                patch.dict(sys.modules, {"flashinfer": flashinfer}),
                patch.object(mod, "select_candidate_block_ids", ids),
                patch.object(mod, "select_decode"),
                patch.object(mod, "write_prefill"),
                patch.object(mod, "decode_scores", return_value=decode),
                patch.object(
                    mod, "prefill_requests", return_value=[(request, [chunk])]
                ),
                patch.object(
                    mod, "get_deep_gemm_prefill_data", return_value=MagicMock()
                ),
                patch.object(
                    mod,
                    "_publish_prefill_blocks",
                    side_effect=lambda **kwargs: (MagicMock(), unsorted.clone()),
                ),
            ):
                published = {
                    "decode": backend.publish_decode(inputs),
                    "deep_gemm_prefill": backend._deep_gemm_publish_prefill(inputs),
                    "torch_prefill": backend._torch_publish_prefill(inputs),
                }
            for path, blocks in published.items():
                with self.subTest(topk_backend=topk_backend, path=path):
                    self.assertTrue(torch.equal(blocks.blocks, expected))

    def test_flashinfer_block_selection_stays_on_the_main_stream(self):
        """The candidate source overlaps its block selection with its own top-k on
        a side stream, except under FlashInfer, whose CUB top-k shares one scratch
        buffer per device between the two."""
        from sglang.srt.layers.attention.dsv4.v41_indexer import sparse_table as mod

        for topk_backend in (DSATopKBackend.SGL_KERNEL, DSATopKBackend.FLASHINFER):
            with self.subTest(topk_backend=topk_backend):
                can_overlap = topk_backend.is_sgl_kernel()
                backend = object.__new__(mod.SparseTableBackend)
                backend.token_to_kv_pool = None
                backend.topk_blocks = 2
                backend.alt_stream = MagicMock(name="alt")
                backend.selector = TopKSelector(topk_backend)
                main = MagicMock(name="main")
                entered = []

                class _Enter:
                    def __init__(self, stream):
                        entered.append(stream)

                    def __enter__(self):
                        return None

                    def __exit__(self, *exc):
                        return False

                data = MagicMock()
                data.paged_logits_args.return_value = (
                    MagicMock(),
                    MagicMock(),
                    MagicMock(),
                    None,
                )
                event = MagicMock()
                logits = MagicMock(name="logits")
                with (
                    patch.object(mod, "get_deep_gemm_decode_data", return_value=data),
                    patch.object(
                        mod, "deep_gemm_fp4_paged_mqa_logits", return_value=logits
                    ),
                    patch.object(
                        mod,
                        "candidate_row_lens",
                        return_value=(MagicMock(), MagicMock()),
                    ),
                    patch.object(mod, "sort_candidate_blocks"),
                    patch.object(mod, "build_sparse_indexer_schedule"),
                    patch.object(mod.torch.cuda, "current_stream", return_value=main),
                    patch.object(mod.torch.cuda, "stream", _Enter),
                    patch.object(mod.torch.cuda, "Event", return_value=event),
                    patch.object(backend.selector, "paged_from_metadata"),
                    patch.object(backend.selector, "amax_blocks"),
                ):
                    backend.publish_decode(MagicMock(is_verify=True))
                alt = backend.alt_stream
                if can_overlap:
                    self.assertEqual(entered, [alt])
                    alt.wait_stream.assert_called_once_with(main)
                    logits.record_stream.assert_called_once_with(alt)
                    event.record.assert_called_once_with(alt)
                    continue
                self.assertEqual(alt.mock_calls, [])
                self.assertNotIn(alt, entered)
                self.assertNotIn(call(alt), logits.record_stream.call_args_list)
                self.assertNotIn(call(alt), event.record.call_args_list)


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
            envs.SGLANG_OPT_DSV4_NONPAGED_INDEXER.override(
                overrides.get("enabled", True)
            ),
            envs.SGLANG_OPT_USE_TILELANG_INDEXER.override(False),
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(False),
            patch(f"{_INDEXER}.is_cuda", return_value=True),
            patch(f"{_INDEXER}.is_hip", return_value=False),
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
            {"enabled": False},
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

    def _build(self, *, num_rows: int, budget, use_topk_v2: bool, **kwargs):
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
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(False),
            envs.SGLANG_OPT_USE_JIT_INDEXER_METADATA.override(False),
            patch(f"{_METADATA}.is_hip", return_value=False),
            patch(f"{_METADATA}.is_xpu", return_value=False),
            patch(f"{_METADATA}._IS_SM120", False),
            patch.object(
                PagedIndexerMetadata, "_mqa_logits_budget", return_value=budget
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


class TestChunkedPagedDecode(CustomTestCase):
    """An eager decode whose paged-MQA metadata is split into row chunks (#40637):
    every DeepGEMM call must get its own chunk's schedule and every top-k its own
    rows and plan, in the candidate publisher and in the dense indexer alike."""

    num_rows, width = 5, 16
    chunks = [slice(0, 2), slice(2, 4), slice(4, 5)]

    def _inputs(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer import DecodeInputs
        from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
            DeepGEMMDecodeData,
        )

        num_rows, width = self.num_rows, self.width
        self.plans = [torch.tensor([i], dtype=torch.uint8) for i in range(3)]
        self.topk_plans = [torch.tensor([i], dtype=torch.int32) for i in range(3)]
        metadata = SimpleNamespace(
            compressed_seq_lens=torch.full((num_rows, 1), width, dtype=torch.int32),
            page_table=torch.zeros((num_rows, 1), dtype=torch.int32),
            deep_gemm_metadata=self.plans,
            max_compressed_seq_len=width,
            compressed_page_size=64,
            topk_metadata_chunks=self.topk_plans,
            use_topk_v2=True,
            rows_per_request=1,
            row_chunks=lambda: list(zip(self.chunks, self.plans)),
            deep_gemm_indices=None,
        )
        inputs = DecodeInputs(
            indexer=None,
            layer_id=0,
            compress_ratio=1,
            freqs_cis=None,
            x=None,
            q_lora=None,
            positions=None,
            req_rows=torch.arange(num_rows),
            paged_metadata=metadata,
            is_verify=True,
            out_page_indices=torch.full((num_rows, 4), -1, dtype=torch.int32),
        )
        data = DeepGEMMDecodeData(
            q_fp4=torch.zeros((num_rows, 1, 2, 64), dtype=torch.int8),
            q_sf=torch.zeros((num_rows, 1, 2), dtype=torch.int32),
            weights=torch.zeros((num_rows, 2), dtype=torch.float32),
            k_cache=torch.zeros((1, 64, 1, 68), dtype=torch.uint8),
        )
        return inputs, data

    def _mocks(self):
        width = self.width
        deep_gemm = MagicMock(
            side_effect=lambda q, *_args, **_kwargs: torch.zeros(
                (q[0].shape[0], width), dtype=torch.float32
            )
        )
        selector = MagicMock(can_overlap_streams=True)
        selector.amax_blocks.side_effect = lambda _logits, lens, _nblocks, topk_blocks: (
            torch.zeros((lens.shape[0], topk_blocks), dtype=torch.int32)
        )
        return deep_gemm, selector

    def _assert_chunked_calls(self, deep_gemm, selector):
        self.assertEqual(deep_gemm.call_count, len(self.chunks))
        for call, plan in zip(deep_gemm.call_args_list, self.plans):
            self.assertIs(call.args[5], plan)
            self.assertIsInstance(call.args[5], torch.Tensor)
        topk = selector.paged_from_metadata
        self.assertEqual(
            [call.kwargs["rows"] for call in topk.call_args_list], self.chunks
        )
        for call, plan in zip(topk.call_args_list, self.topk_plans):
            self.assertIs(call.kwargs["plan"], plan)

    def test_candidate_publisher_takes_one_schedule_per_call(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer import sparse_table as mod

        inputs, data = self._inputs()
        backend = object.__new__(mod.SparseTableBackend)
        backend.token_to_kv_pool = None
        backend.topk_blocks = 2
        deep_gemm, selector = self._mocks()
        backend.selector = selector
        event = MagicMock()
        stream = MagicMock()
        with (
            patch.object(mod, "get_deep_gemm_decode_data", return_value=data),
            patch.object(mod, "deep_gemm_fp4_paged_mqa_logits", deep_gemm),
            patch.object(
                mod,
                "candidate_row_lens",
                side_effect=lambda lens, _topk: (
                    torch.ones_like(lens),
                    lens.clone(),
                ),
            ),
            patch.object(
                mod,
                "sort_candidate_blocks",
                side_effect=lambda blocks, *_args: blocks + 1,
            ),
            patch.object(
                mod,
                "build_sparse_indexer_schedule",
                return_value=torch.tensor([7], dtype=torch.uint8),
            ),
            patch.object(mod.torch.cuda, "Event", return_value=event),
            patch.object(mod.torch.cuda, "current_stream", return_value=stream),
        ):
            table = backend.publish_decode(inputs)

        self._assert_chunked_calls(deep_gemm, selector)
        self.assertEqual(table.blocks.shape, (self.num_rows, backend.topk_blocks))
        self.assertEqual(table.phys_blocks.shape, table.blocks.shape)
        self.assertEqual(table.valid_lens.shape, (self.num_rows,))
        event.record.assert_called_once_with(stream)

    def test_dense_decode_takes_one_schedule_per_call(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer import full_topk as mod

        inputs, data = self._inputs()
        indexer = object.__new__(mod.FullTopKIndexer)
        indexer.token_to_kv_pool = None
        indexer.use_deep_gemm_decode = True
        deep_gemm, selector = self._mocks()
        indexer.selector = selector
        with (
            patch.object(mod, "get_deep_gemm_decode_data", return_value=data),
            patch.object(mod, "deep_gemm_fp4_paged_mqa_logits", deep_gemm),
        ):
            indexer.topk_decode(inputs)

        self._assert_chunked_calls(deep_gemm, selector)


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
