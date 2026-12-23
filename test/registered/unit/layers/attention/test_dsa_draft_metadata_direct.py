"""Unit tests for direct DSA multi-step draft replay and MetadataGlueGraph leaves."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnMultiStepBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSADraftMetadataDirect(unittest.TestCase):
    def test_chain_draft_replay_writes_directly_without_precompute_copies(self):
        multi = DeepseekSparseAttnMultiStepBackend.__new__(
            DeepseekSparseAttnMultiStepBackend
        )
        b0 = SimpleNamespace(
            draft_decode_len=1,
            requires_eager_metadata=False,
            _apply_cuda_graph_metadata=MagicMock(),
            _precompute_replay_metadata=MagicMock(
                side_effect=AssertionError("should not precompute")
            ),
            init_forward_metadata_replay_cuda_graph_from_precomputed=MagicMock(
                side_effect=AssertionError("should not copy from precomputed")
            ),
        )
        b1 = SimpleNamespace(
            draft_decode_len=2,
            requires_eager_metadata=False,
            _apply_cuda_graph_metadata=MagicMock(),
            _precompute_replay_metadata=MagicMock(
                side_effect=AssertionError("should not precompute")
            ),
            init_forward_metadata_replay_cuda_graph_from_precomputed=MagicMock(
                side_effect=AssertionError("should not copy from precomputed")
            ),
        )
        multi.attn_backends = [b0, b1]
        multi.speculative_num_steps = 3

        fb = SimpleNamespace(
            batch_size=2,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            seq_lens=torch.tensor([16, 32], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([16, 32], dtype=torch.int64),
        )

        self.assertFalse(multi.requires_eager_metadata)
        multi._init_forward_metadata_replay(fb)

        for b in (b0, b1):
            b._apply_cuda_graph_metadata.assert_called_once_with(
                bs=2,
                req_pool_indices=fb.req_pool_indices,
                seq_lens=fb.seq_lens,
                seq_lens_cpu=fb.seq_lens_cpu,
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
            )
            b._precompute_replay_metadata.assert_not_called()

    def test_requires_eager_metadata_propagates_from_any_leaf(self):
        multi = DeepseekSparseAttnMultiStepBackend.__new__(
            DeepseekSparseAttnMultiStepBackend
        )
        multi.attn_backends = [
            SimpleNamespace(requires_eager_metadata=False),
            SimpleNamespace(requires_eager_metadata=True),
        ]
        self.assertTrue(multi.requires_eager_metadata)

    def test_metadata_glue_leaves_discovers_multistep_attn_backends(self):
        leaf0 = SimpleNamespace(requires_eager_metadata=False, forward_metadata="m0")
        leaf1 = SimpleNamespace(requires_eager_metadata=False, forward_metadata="m1")
        multi = DeepseekSparseAttnMultiStepBackend.__new__(
            DeepseekSparseAttnMultiStepBackend
        )
        multi.attn_backends = [leaf0, leaf1]
        leaves = MetadataGlueGraph._leaves(multi)
        self.assertIn(leaf0, leaves)
        self.assertIn(leaf1, leaves)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
