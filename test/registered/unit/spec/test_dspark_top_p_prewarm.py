import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.kernels.ops.speculative.dspark import dspark_accept, top_p_probs
from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTopPAcceptPrewarm(CustomTestCase):
    def setUp(self):
        # The switch is read once per process; each case sets its own.
        dspark_accept._top_p_one_call.cache_clear()
        self.addCleanup(dspark_accept._top_p_one_call.cache_clear)

    def _prewarm(self, *, switch: bool, nvidia: bool = True):
        with (
            envs.SGLANG_DSPARK_TOP_P_ONE_CALL.override(switch),
            mock.patch.object(dspark_accept, "is_cuda", return_value=nvidia),
            mock.patch.object(top_p_probs, "_jit_module") as load,
        ):
            dspark_accept.prewarm_top_p_accept()
        return load

    def test_switch_off_loads_nothing(self):
        self._prewarm(switch=False).assert_not_called()

    def test_switch_on_loads_the_module_once(self):
        self._prewarm(switch=True).assert_called_once_with()

    def test_switch_on_away_from_nvidia_loads_nothing(self):
        self._prewarm(switch=True, nvidia=False).assert_not_called()


class TestWorkerPrewarmSampling(CustomTestCase):
    def _prewarm(self, *, hosts_draft: bool, cuda: bool):
        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker._hosts_draft = hosts_draft
        result = object()
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(prewarm_sampling=lambda: result)
        )
        with (
            mock.patch.object(dspark_worker_v2, "is_cuda", return_value=cuda),
            mock.patch.object(dspark_worker_v2, "prewarm_top_p_accept") as prewarm,
        ):
            # The target runner's result is passed through unchanged.
            self.assertIs(worker.prewarm_sampling(), result)
        return prewarm

    def test_draft_host_on_cuda_prewarms(self):
        self._prewarm(hosts_draft=True, cuda=True).assert_called_once_with()

    def test_other_ranks_and_devices_do_not(self):
        self._prewarm(hosts_draft=False, cuda=True).assert_not_called()
        self._prewarm(hosts_draft=True, cuda=False).assert_not_called()


if __name__ == "__main__":
    unittest.main()
