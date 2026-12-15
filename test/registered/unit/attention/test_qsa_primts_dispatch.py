"""A 512-column QSA selection can name four- or eight-token blocks."""

import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrimTSSparseDispatch(CustomTestCase):
    def test_eight_token_blocks_keep_the_existing_reader_and_expansion(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        cfg = SimpleNamespace(
            indexer_n_heads=32,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_compress_ratio=8,
            indexer_budget=4096,
        )
        runner = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=cfg))
        with patch.object(envs.SGLANG_QSA_FP4_PRIMTS, "get", return_value=True):
            backend = QwenSparseAttnBackend(runner)
        self.assertEqual(backend.qsa_profile.block_topk, 512)
        self.assertIsNone(backend.primts)
        self.assertFalse(backend._can_defer_block_expansion(ForwardMode.EXTEND))
        self.assertIsNone(
            backend._primts_pages(None, None, ForwardMode.EXTEND, None, graph=False)
        )

        # On this non-PrimTS profile, compressed block 1 really names slots 8..15.
        indexer = SimpleNamespace(
            decode_logical_positions=torch.tensor([15], dtype=torch.int32),
            get_seqlens_int32=lambda: torch.tensor([16], dtype=torch.int32),
        )
        blocks = torch.full((1, 512), -1, dtype=torch.int32)
        blocks[0, 0] = 1
        actual = backend._expand_block_indices(
            blocks, SimpleNamespace(indexer_metadata=indexer)
        )
        self.assertEqual(actual[actual >= 0].tolist(), list(range(8, 16)))

    def test_prefill_capacity_covers_boundary_tokens(self):
        from sglang.srt.layers.attention.qsa.primts import prefill_capacity_bound

        for length, bound in (
            (1, 1),
            (447, 447),
            (448, 448),
            (511, 511),
            (512, 512),
            (513, 2048),
            (1024, 2048),
            (1984, 2048),
            (2048, 2048),
            (2049, 4096),
            (4032, 4096),
            (4096, 4096),
            (4097, 8192),
            (8128, 8192),
            (8192, 8192),
            (8193, 16384),
            (16384, 16384),
            (16385, 16385),
            (16512, 16512),
        ):
            with self.subTest(length=length):
                self.assertEqual(prefill_capacity_bound(length), bound)
                self.assertGreaterEqual(bound, length)

    def test_contiguous_unaligned_query_is_copied_before_fi(self):
        from sglang.srt.layers.attention.qsa.primts import _aligned_query

        memory = torch.arange(4097, dtype=torch.float32).to(torch.bfloat16)
        aligned = memory[:-1].view(1, 16, 256)
        shifted = memory[1:].view_as(aligned)
        self.assertTrue(shifted.is_contiguous())
        self.assertEqual(shifted.data_ptr() % 16, 2)
        self.assertIs(_aligned_query(aligned), aligned)
        prepared = _aligned_query(shifted)
        self.assertEqual(prepared.data_ptr() % 16, 0)
        self.assertTrue(
            torch.equal(prepared.view(torch.int16), shifted.view(torch.int16))
        )

    def test_incomplete_qtoken_api_does_not_enable_primts(self):
        from sglang.srt.layers.attention.qsa.primts import _api

        def plan(*, tuning, partial_o_dtype):
            pass

        def workspace(*, partial_o_dtype):
            pass

        def run(*, kv_scale_factors):
            pass

        wrapper = SimpleNamespace(plan=plan, run=run)
        api = SimpleNamespace(
            AttentionTuning=SimpleNamespace,
            QTokenKvBlockSparsePagedTSWrapper=wrapper,
            get_q_token_kv_block_sparse_workspace_size=workspace,
        )
        self.addCleanup(_api.cache_clear)
        with patch.dict(sys.modules, {"flashinfer.attention.prims_ts": api}):
            _api.cache_clear()
            expected = SimpleNamespace(softmax_rescale_threshold_log2=0.0)
            self.assertEqual(_api(), (wrapper, workspace, expected))
            with patch.object(api, "AttentionTuning", None):
                _api.cache_clear()
                self.assertIsNone(_api())
            for obj, name, incomplete in (
                (api, "AttentionTuning", lambda: None),
                (wrapper, "plan", lambda *, tuning: None),
                (wrapper, "plan", lambda *, partial_o_dtype: None),
                (wrapper, "run", lambda: None),
                (api, "get_q_token_kv_block_sparse_workspace_size", lambda: 0),
            ):
                with self.subTest(name=name), patch.object(obj, name, incomplete):
                    _api.cache_clear()
                    self.assertIsNone(_api())

    def test_prescale_rounds_before_the_dot_product(self):
        from sglang.srt.layers.attention.qsa.primts import PrimTSReader

        # [1, 3] dot [3, -1] cancels exactly before the BF16 rounding.
        q = torch.tensor([1, 3], dtype=torch.bfloat16).repeat(1, 16, 128)
        k = torch.tensor([3, -1], dtype=torch.float32).repeat(128)
        for enabled in (True, False):
            reader = PrimTSReader(split_kv=enabled)
            for prefill in (True, False):
                scaled, scale, split = reader.prepare_math(q, 1 / 16, prefill=prefill)
                self.assertEqual(scaled.dtype, torch.bfloat16)
                self.assertEqual(scaled.shape, q.shape)
                self.assertEqual(torch.dot(scaled[0, 0].float(), k).item(), 0.1875)
                self.assertEqual(scale, math.log(2))
                self.assertIs(split, enabled and not prefill)
        self.assertEqual(torch.dot(q[0, 0].float(), k).item(), 0)
        with self.assertRaises(ValueError):
            reader.prepare_math(q, 1 / 8, prefill=False)

    def test_workspace_and_plan_agree_on_partial_precision(self):
        from sglang.srt.layers.attention.qsa import primts, primts_compact

        plans = []
        sizes = []
        scales = []

        def size(query, keys, table, **options):
            sizes.append(options)
            return 513 if options["partial_o_dtype"] is torch.float32 else 255

        class Wrapper:
            def plan(self, *args, **options):
                plans.append(options)

            def run(self, query, *args, **options):
                scales.append(options["sm_scale"])
                options["out"].copy_(query)

        tuning = SimpleNamespace(softmax_rescale_threshold_log2=0.0)
        api = (Wrapper, size, tuning)
        q = torch.ones((8, 16, 256), dtype=torch.bfloat16)
        planes = [
            torch.zeros((64, 2, width), dtype=torch.uint8)
            for width in (128, 128, 16, 16)
        ]
        blocks = torch.zeros((8, 512), dtype=torch.int32)
        requests = torch.zeros(8, dtype=torch.int32)
        positions = torch.arange(8, dtype=torch.int32)
        layout = SimpleNamespace(
            table=torch.zeros((1, 1), dtype=torch.int32),
            owners=torch.zeros(1, dtype=torch.int32),
            fill_v_scales=lambda src, dst: None,
        )
        with (
            patch.object(primts_compact, "_api", return_value=api),
            patch.object(primts, "_api", return_value=api),
            patch.object(primts, "_supports_planes", return_value=True),
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=1),
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "Event"),
        ):
            for split in (True, False):
                reader = primts.PrimTSReader(split_kv=split)
                for prefill in (True, False):
                    y = reader.attend(
                        q,
                        (planes[0], planes[1], tuple(planes[2:])),
                        layout,
                        blocks,
                        requests,
                        positions,
                        1 / 16,
                        prefill=prefill,
                        lengths=(8,) if prefill else (),
                    )
                    self.assertEqual(y[0, 0, 0].item(), 0.09033203125)
                primts_compact._Binding(q.view(8, 1, 1, 16, 256), split_kv=split)

        # Eager prefill, eager paged, compact graph for each split policy.
        self.assertEqual(scales, [math.log(2)] * 4)
        self.assertEqual(len(plans), 6)
        self.assertEqual(len(sizes), 6)
        for plan, workspace, expected in zip(
            plans, sizes, (False, True, True, False, False, False)
        ):
            self.assertIs(plan["tuning"], tuning)
            self.assertNotIn("tuning", workspace)
            for options in (plan, workspace):
                self.assertIs(options["split_kv"], expected)
                self.assertIs(
                    options["partial_o_dtype"], torch.float32 if expected else None
                )
            self.assertEqual(plan["workspace_buffer"].numel(), 768 if expected else 256)

    def test_phase_selection_precedes_layout_and_graph_admission(self):
        from sglang.srt.layers.attention.qsa.primts import PrimTSReader
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = QwenSparseAttnBackend()
        backend._mtp_shared_sparse_indices = None
        for phase in ("all", "prefill", "paged"):
            backend.primts = PrimTSReader(phase)
            for mode in (
                ForwardMode.EXTEND,
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
            ):
                enabled = phase == "all" or (mode == ForwardMode.EXTEND) == (
                    phase == "prefill"
                )
                self.assertEqual(backend._primts_selected(mode), enabled)
                if not enabled:
                    self.assertIsNone(
                        backend._primts_pages(None, None, mode, None, graph=False)
                    )
                    with patch.object(
                        backend, "_primts_pages", side_effect=AssertionError
                    ):
                        self.assertTrue(
                            backend.primts_graph_pages_representable(
                                SimpleNamespace(forward_mode=mode)
                            )
                        )
        with self.assertRaises(ValueError):
            PrimTSReader("unknown")

    def test_unrepresentable_active_layout_declines_a_captured_graph(self):
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )

        backend = QwenSparseAttnBackend()
        backend.primts = SimpleNamespace(phase="all")
        backend._mtp_shared_sparse_indices = None
        batch = SimpleNamespace(
            req_pool_indices=torch.tensor([1]),
            seq_lens=torch.tensor([64]),
            forward_mode=None,
            spec_info=None,
        )
        with patch.object(backend, "_primts_pages", return_value=None):
            self.assertFalse(backend.primts_graph_pages_representable(batch))


if __name__ == "__main__":
    unittest.main()
