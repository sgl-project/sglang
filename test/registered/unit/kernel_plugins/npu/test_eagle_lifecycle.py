import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.speculative import eagle_megakernel
from sglang.srt.speculative.eagle_megakernel import init_eagle_draft_runtime
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestEagleLifecycle(unittest.TestCase):
    def test_stock_keeps_graph_choice_and_executes_the_model_once(self):
        runtime = eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME
        runner, forward_batch = Mock(), Mock()
        stock = Mock(return_value=object())

        self.assertFalse(
            runtime.owns_draft_round(runner=runner, forward_batch=forward_batch)
        )
        self.assertIs(
            runtime.run_draft_step(
                runner=runner, forward_batch=forward_batch, stock=stock
            ),
            stock.return_value,
        )
        stock.assert_called_once_with()

    def test_nextn_binding_provides_the_draft_runtime(self):
        runtime = object()
        npu_binding = NS(role="nextn", draft_runtime=Mock(return_value=runtime))
        worker = NS(draft_runner=NS(npu_binding=npu_binding))
        self.assertIs(init_eagle_draft_runtime(draft_worker=worker), runtime)
        npu_binding.draft_runtime.assert_called_once_with(worker)

    def test_stock_and_nvidia_keep_their_strategy(self):
        worker = NS(draft_runner=NS())
        nvidia = object.__new__(eagle_megakernel.EagleMegakernel)
        for specialized in (None, nvidia):
            with patch.object(
                eagle_megakernel, "init_eagle_megakernel", return_value=specialized
            ) as resolve:
                runtime = init_eagle_draft_runtime(draft_worker=worker)
                resolve.assert_called_once_with(draft_worker=worker)
            self.assertIs(
                runtime, specialized or eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME
            )
            self.assertIsNone(
                runtime.replay_draft_graph(
                    runner=Mock(),
                    batch=Mock(),
                    forward_batch=Mock(),
                    can_run_graph=True,
                )
            )


if __name__ == "__main__":
    unittest.main()
