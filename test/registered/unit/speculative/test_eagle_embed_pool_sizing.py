"""Draft-only weight copies must be gone when DSV4 EAGLE profiles its KV pool.

Uses real Eagle sharing and DSV4 parameter binding with small CPU tensors.
Only device cache/synchronization calls are stubbed; no model/GPU is loaded.
"""

import unittest
import weakref
from types import SimpleNamespace as NS
from unittest.mock import patch

from torch import nn

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN
from sglang.srt.runtime_context import ParallelContext, get_context
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def model_fixture(cls, vocab):
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(vocab, 8)
    model.lm_head = nn.Linear(8, 16, bias=False)
    return model


def worker_fixture(draft_vocab, algorithm=SpeculativeAlgorithm.EAGLE, arch=None):
    target = model_fixture(DeepseekV4ForCausalLM, 64)
    draft = model_fixture(DeepseekV4ForCausalLMNextN, draft_vocab)
    worker = EagleDraftWorker.__new__(EagleDraftWorker)
    worker.speculative_algorithm = algorithm
    worker.target_worker = NS(
        model_runner=NS(
            model=target,
            model_config=NS(
                hf_config=NS(architectures=[arch or "DeepseekV4ForCausalLM"]),
                model_path="dummy",
                revision=None,
            ),
            load_config=None,
        )
    )
    worker.draft_runner = NS(model=draft)
    worker.target_embed_and_head_shared = False
    return worker


def resident_parameter_bytes(worker):
    models = (worker.target_worker.model_runner.model, worker.draft_runner.model)
    parameters = {id(p): p for model in models for p in model.parameters()}
    return sum(p.numel() * p.element_size() for p in parameters.values())


class TestEagleEmbedPoolSizing(CustomTestCase):
    def test_local_dp_and_cp_draft_copies_are_released_before_budget_observation(self):
        """A full DP draft table and a CP shard must not yield different KV budgets."""
        before, after = [], []
        with (
            get_context().override_server_args(speculative_token_map=None),
            envs.SGLANG_ENABLE_EMBED_REPLICATION.override(False),
            patch.object(
                ParallelContext, "requires_rank_local_token_rows", return_value=True
            ),
            patch(
                "torch.get_device_module",
                return_value=NS(empty_cache=lambda: None, synchronize=lambda: None),
            ),
        ):
            for vocab in (64, 16):
                with self.subTest(draft_vocab=vocab):
                    worker = worker_fixture(vocab)
                    embed_copy = weakref.ref(
                        worker.draft_runner.model.model.embed_tokens.weight
                    )
                    head_copy = weakref.ref(worker.draft_runner.model.lm_head.weight)
                    before.append(resident_parameter_bytes(worker))
                    worker._maybe_share_embed_before_pool_sizing()
                    # This is the observable pool-planner boundary: actual live
                    # Parameters, not mocked allocator bytes or mock call counts.
                    after.append(resident_parameter_bytes(worker))
                    self.assertTrue(worker.target_embed_and_head_shared)
                    self.assertIsNone(embed_copy())
                    self.assertIsNone(head_copy())
                    target = worker.target_worker.model_runner.model
                    self.assertIs(
                        worker.draft_runner.model.model.embed_tokens.weight,
                        target.model.embed_tokens.weight,
                    )
                    self.assertIs(
                        worker.draft_runner.model.lm_head.weight, target.lm_head.weight
                    )
            self.assertGreater(before[0], before[1])
            self.assertEqual(after[0], after[1])

    def test_nonlocal_dsv4_keeps_draft_parameters_until_late_sharing(self):
        """The local pool-sizing fix must not change default DSV4 budgets."""
        with (
            get_context().override_server_args(speculative_token_map=None),
            envs.SGLANG_ENABLE_EMBED_REPLICATION.override(False),
            patch(
                "torch.get_device_module",
                return_value=NS(empty_cache=lambda: None, synchronize=lambda: None),
            ),
        ):
            worker = worker_fixture(64)
            draft_weight = worker.draft_runner.model.model.embed_tokens.weight
            before = resident_parameter_bytes(worker)
            worker._maybe_share_embed_before_pool_sizing()
            self.assertFalse(worker.target_embed_and_head_shared)
            self.assertIs(
                worker.draft_runner.model.model.embed_tokens.weight, draft_weight
            )
            self.assertEqual(resident_parameter_bytes(worker), before)

    def test_non_dsv4_and_non_eagle_keep_late_sharing_without_replication(self):
        """The extra early-share path must not select unrelated workers/models."""
        cases = (
            (SpeculativeAlgorithm.EAGLE, "DeepseekV3ForCausalLM"),
            (SpeculativeAlgorithm.EAGLE3, "DeepseekV4ForCausalLM"),
            (SpeculativeAlgorithm.DSPARK, "DeepseekV4ForCausalLM"),
        )
        with envs.SGLANG_ENABLE_EMBED_REPLICATION.override(False):
            for algorithm, arch in cases:
                with self.subTest(algorithm=algorithm, arch=arch):
                    worker = worker_fixture(64, algorithm, arch)
                    before = resident_parameter_bytes(worker)
                    worker._maybe_share_embed_before_pool_sizing()
                    self.assertFalse(worker.target_embed_and_head_shared)
                    self.assertEqual(resident_parameter_bytes(worker), before)

    def test_existing_replication_path_still_releases_non_dsv4_copies(self):
        """Adding the DSV4 condition must not replace the existing opt-in branch."""
        with (
            get_context().override_server_args(speculative_token_map=None),
            envs.SGLANG_ENABLE_EMBED_REPLICATION.override(True),
            patch(
                "torch.get_device_module",
                return_value=NS(empty_cache=lambda: None, synchronize=lambda: None),
            ),
        ):
            worker = worker_fixture(64, arch="DeepseekV3ForCausalLM")
            copy = weakref.ref(worker.draft_runner.model.model.embed_tokens.weight)
            worker._maybe_share_embed_before_pool_sizing()
            self.assertTrue(worker.target_embed_and_head_shared)
            self.assertIsNone(copy())


if __name__ == "__main__":
    unittest.main()
