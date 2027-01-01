"""Unit tests for default NPU sampling backend resolution."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.hardware_backend.npu.utils import set_default_server_args
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestNPUDefaultSamplingBackend(unittest.TestCase):
    def _run_set_defaults(self, sampling_backend=None):
        recorded = {}

        def fake_declare_resolution(args, source, **kwargs):
            recorded.update(kwargs)

        cfg = SimpleNamespace(
            sampling_backend=sampling_backend,
            page_size=128,
            chunked_prefill_size=8192,
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=64)),
            tp_size=8,
            enable_hierarchical_cache=False,
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_mode="null",
            disaggregation_decode_retraction_backup=None,
        )
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.resolving_view",
                return_value=cfg,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.declare_resolution",
                side_effect=fake_declare_resolution,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
                return_value=96 * 1024,
            ),
        ):
            set_default_server_args(SimpleNamespace())
        return recorded

    def test_defaults_to_ascend_when_unset(self):
        recorded = self._run_set_defaults(sampling_backend=None)
        self.assertEqual(recorded.get("sampling_backend"), "ascend")

    def test_preserves_explicit_sampling_backend(self):
        recorded = self._run_set_defaults(sampling_backend="pytorch")
        self.assertNotIn("sampling_backend", recorded)


if __name__ == "__main__":
    unittest.main()
