"""CUDA graph-pool borrowing allocator and lifetime regression tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_utils
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.graph_pool_borrow_fixture import (
    setup_graph_pool_borrow,
    teardown_graph_pool_borrow,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=16, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=16, stage="extra-a", runner_config="1-gpu-small-amd")


class TestGraphPoolBorrow(CustomTestCase):
    def setUp(self):
        super().setUp()
        setup_graph_pool_borrow(self)

    def tearDown(self):
        teardown_graph_pool_borrow()

    def test_eagle_non_greedy_probabilities_do_not_borrow_graph_pool(self):
        def fake_sampling(**kwargs):
            kwargs["predicts"].fill_(3)
            kwargs["accept_index"].fill_(0)
            kwargs["accept_token_num"].fill_(1)

        verify_input = SimpleNamespace(
            draft_token_num=2,
            draft_token=torch.tensor([1, 2], dtype=torch.int32),
            max_tree_depth=2,
            tree_topk=1,
            retrieve_index=torch.zeros((1, 2), dtype=torch.int32),
            retrieve_next_token=torch.zeros((1, 2), dtype=torch.int32),
            retrieve_next_sibling=torch.zeros((1, 2), dtype=torch.int32),
            draft_probs=None,
        )
        sampling_info = SimpleNamespace(
            penalties=None,
            logit_bias=None,
            facts=SamplingFacts(),
            temperatures=torch.ones((1, 1)),
            sampling_seeds=None,
        )
        batch = SimpleNamespace(
            device="cpu",
            seq_lens=torch.tensor([4], dtype=torch.int32),
            sampling_info=sampling_info,
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        logits_output = SimpleNamespace(
            next_token_logits=torch.randn((2, 8)),
            next_token_logits_layout=None,
        )
        spec_config = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        tp_group = SimpleNamespace(world_size=1)

        with (
            patch.object(pool, "borrow_graph_pool") as borrow_graph_pool,
            patch.object(eagle_utils, "get_spec", return_value=spec_config),
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=False,
            ),
            get_parallel().override(tp_group=tp_group),
            patch.object(
                eagle_utils,
                "tree_speculative_sampling_target_only",
                side_effect=fake_sampling,
            ),
        ):
            predict, accept_lens, accept_index = eagle_utils.eagle_sample(
                verify_input,
                batch,
                logits_output,
                logits_output.next_token_logits,
                sampling_info,
                watermark=False,
            )

        borrow_graph_pool.assert_not_called()
        self.assertTrue(torch.equal(predict, torch.full_like(predict, 3)))
        self.assertTrue(torch.equal(accept_lens, torch.full_like(accept_lens, 2)))
        self.assertTrue(torch.equal(accept_index, torch.zeros_like(accept_index)))


if __name__ == "__main__":
    unittest.main()
