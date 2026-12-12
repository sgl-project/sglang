"""A model that places its own experts under --enable-eplb (eplb_by_model) gets no generic EPLBManager:
its rebalance would read model.routed_experts_weights_of_layer, which such a model does not have."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.model_executor import model_runner
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase


class TestEplbByModelGate(CustomTestCase):
    def _manager(self, **fields):
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)
        runner = SimpleNamespace(is_draft_worker=False, model_config=None)
        with patch.object(model_runner, "EPLBManager", lambda **kwargs: "generic"):
            model_runner.ModelRunner.maybe_init_eplb_manager(runner)
        return runner.eplb_manager

    def test_model_placement_skips_the_generic_manager(self):
        self.assertIsNone(self._manager(enable_eplb=True, eplb_by_model=True))

    def test_other_models_keep_the_generic_manager(self):
        self.assertEqual(
            self._manager(enable_eplb=True, eplb_by_model=False), "generic"
        )
        self.assertIsNone(self._manager(enable_eplb=False, eplb_by_model=False))


if __name__ == "__main__":
    unittest.main()
