import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.model_execution import ModelRole, roles_with_models
from sglang.srt.speculative import depth_worker
from sglang.srt.speculative.depth_worker import DepthWorker, resolve_depth_model
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDepthWorker(unittest.TestCase):
    def test_depth_uses_only_target_model_role(self):
        self.assertEqual(
            roles_with_models(SpeculativeAlgorithm.DEPTH), (ModelRole.TARGET,)
        )

    def test_uses_target_memory_pool_with_sampling_pool(self):
        model = SimpleNamespace(total_ut_steps=4, set_draft_depth=Mock())
        req_pool, kv_allocator, sampling_pool = object(), object(), object()
        worker = object.__new__(DepthWorker)
        worker._target_worker = SimpleNamespace(
            get_memory_pool=lambda: (req_pool, kv_allocator, sampling_pool)
        )
        worker.model_runner = SimpleNamespace(
            model=SimpleNamespace(model=model), max_running_requests=16
        )
        worker.draft_depth = 1
        worker._init_preallocated_tensors = Mock()

        worker.alloc_memory_pool()

        self.assertIs(worker.req_to_token_pool, req_pool)
        self.assertIs(worker.token_to_kv_pool_allocator, kv_allocator)
        self.assertIs(worker._depth_model, model)
        worker._init_preallocated_tensors.assert_called_once_with()

    def test_rejects_full_depth_drafting(self):
        model = SimpleNamespace(total_ut_steps=4, set_draft_depth=Mock())
        with self.assertRaisesRegex(ValueError, "must be in"):
            resolve_depth_model(model, 4)

    def test_restores_full_depth_after_failed_draft(self):
        worker = object.__new__(DepthWorker)
        model = SimpleNamespace(depth=None)
        model.set_draft_depth = lambda value: setattr(model, "depth", value)
        worker._depth_model = model
        worker.draft_depth = 1
        worker.model_runner = SimpleNamespace(runner_ids=Mock())
        worker._target_worker = SimpleNamespace(
            forward_batch_generation=Mock(side_effect=RuntimeError("draft failed"))
        )
        worker._draft_step_mask = torch.ones(1, dtype=torch.bool)
        worker._draft_step_index = torch.zeros((1, 1), dtype=torch.int64)
        worker._draft_step_none = torch.full((1, 1), -1, dtype=torch.int64)
        ids = torch.tensor([1])
        with (
            patch.object(depth_worker, "NgramVerifyInput"),
            patch.object(depth_worker, "ForwardBatch"),
            self.assertRaisesRegex(RuntimeError, "draft failed"),
        ):
            worker._run_shallow_step(
                SimpleNamespace(req_pool_indices=ids), ids, ids, ids, ids, ids, 1
            )
        self.assertIsNone(model.depth)


if __name__ == "__main__":
    unittest.main()
