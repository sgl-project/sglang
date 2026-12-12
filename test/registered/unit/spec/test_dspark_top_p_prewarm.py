import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.kernels.ops.speculative.dspark import dspark_accept, top_p_probs
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTopPAcceptPrewarm(CustomTestCase):
    def setUp(self):
        # The platform gate is resolved once per process; each case sets its own.
        dspark_accept.top_p_one_call.cache_clear()
        self.addCleanup(dspark_accept.top_p_one_call.cache_clear)

    def _prewarm(self, *, nvidia: bool, headers: bool = True):
        with (
            mock.patch.object(dspark_accept, "is_cuda", return_value=nvidia),
            mock.patch.object(
                top_p_probs, "air_top_p_headers_available", return_value=headers
            ),
            mock.patch.object(top_p_probs, "_jit_module") as load,
        ):
            dspark_accept.prewarm_top_p_accept()
        return load

    def test_nvidia_loads_the_module_once(self):
        self._prewarm(nvidia=True).assert_called_once_with()

    def test_away_from_nvidia_loads_nothing(self):
        self._prewarm(nvidia=False).assert_not_called()

    def test_without_the_air_header_loads_nothing(self):
        self._prewarm(nvidia=True, headers=False).assert_not_called()


class TestAirTopPHeaderCheck(CustomTestCase):
    def setUp(self):
        dspark_accept.top_p_one_call.cache_clear()
        self.addCleanup(dspark_accept.top_p_one_call.cache_clear)

    def _available(self, include_paths=None, error=None):
        def fake_paths():
            if error is not None:
                raise error
            return include_paths

        with mock.patch(
            "sglang.kernels.jit.utils.deps.get_flashinfer_include_paths",
            side_effect=fake_paths,
        ):
            return top_p_probs.air_top_p_headers_available()

    def test_found_on_an_include_path(self):
        with (
            tempfile.TemporaryDirectory() as empty,
            tempfile.TemporaryDirectory() as root,
        ):
            os.makedirs(os.path.join(root, "flashinfer"))
            open(os.path.join(root, "flashinfer", "air_top_p.cuh"), "w").close()
            self.assertTrue(self._available([empty, root]))

    def test_missing_from_every_include_path(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertFalse(self._available([root]))

    def test_no_flashinfer_sources(self):
        self.assertFalse(self._available(error=RuntimeError("no flashinfer")))

    def test_gate_is_off_without_the_header(self):
        with (
            mock.patch.object(dspark_accept, "is_cuda", return_value=True),
            mock.patch.object(
                top_p_probs, "air_top_p_headers_available", return_value=False
            ),
        ):
            self.assertFalse(dspark_accept.top_p_one_call())

    def test_gate_never_looks_for_headers_away_from_nvidia(self):
        with (
            mock.patch.object(dspark_accept, "is_cuda", return_value=False),
            mock.patch.object(top_p_probs, "air_top_p_headers_available") as check,
        ):
            self.assertFalse(dspark_accept.top_p_one_call())
        check.assert_not_called()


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
