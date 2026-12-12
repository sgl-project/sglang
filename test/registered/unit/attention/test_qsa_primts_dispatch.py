"""A 512-column QSA selection can name four- or eight-token blocks."""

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
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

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
            (8193, 8193),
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

    def test_phase_selection_precedes_layout_and_graph_admission(self):
        from sglang.srt.layers.attention.qsa.primts import PrimTSReader
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        backend = object.__new__(QwenSparseAttnBackend)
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

        backend = object.__new__(QwenSparseAttnBackend)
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
