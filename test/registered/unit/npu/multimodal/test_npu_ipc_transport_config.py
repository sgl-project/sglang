"""NPU IPC needs one tokenizer process to own its cached feature mappings."""

import unittest

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.serving_hook import handle_multimodal_feature_transport
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestNpuIpcTransportConfig(CustomTestCase):
    @override_platform(is_npu=True)
    def test_rejects_multiple_tokenizer_workers(self):
        """Multi-worker layouts can replace the pool owner before schedulers exit."""
        server_args = ServerArgs(
            model_path="dummy",
            mm_feature_transport="npu_ipc",
            tokenizer_worker_num=2,
        )

        with self.assertRaisesRegex(ValueError, "single tokenizer worker"):
            handle_multimodal_feature_transport(server_args)

    @override_platform(is_npu=True)
    def test_accepts_single_tokenizer_worker(self):
        """One tokenizer process keeps its pool alive for the scheduler lifetime."""
        server_args = ServerArgs(
            model_path="dummy",
            mm_feature_transport="npu_ipc",
            tokenizer_worker_num=1,
        )

        handle_multimodal_feature_transport(server_args)

        self.assertEqual(
            resolution_result(server_args, "mm_feature_transport"), "npu_ipc"
        )


if __name__ == "__main__":
    unittest.main()
