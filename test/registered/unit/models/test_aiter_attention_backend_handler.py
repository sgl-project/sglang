import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.models.deepseek_common import attention_backend_handler as handler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAiterOverCapacityExtend(CustomTestCase):
    def _extend_batch(self):
        return SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True)
        )

    def test_over_capacity_extend_stays_chunked_in_graph_replay(self):
        batch = self._extend_batch()
        for graph_flag in (
            "is_in_breakable_cuda_graph",
            "is_in_tc_piecewise_cuda_graph",
        ):
            with (
                self.subTest(graph_flag=graph_flag),
                patch.object(handler, "_support_mha_one_shot", return_value=False),
                patch.object(handler, "_is_graph_capturing", return_value=False),
                patch.object(handler, graph_flag, return_value=True),
            ):
                method = handler.handle_attention_aiter(None, batch)
            self.assertEqual(method, handler.AttnForwardMethod.MHA_CHUNKED_KV)

    def test_in_capacity_extend_uses_mha_in_graph_replay(self):
        batch = self._extend_batch()
        with (
            patch.object(handler, "_support_mha_one_shot", return_value=True),
            patch.object(handler, "_is_graph_capturing", return_value=False),
            patch.object(handler, "is_in_breakable_cuda_graph", return_value=True),
        ):
            method = handler.handle_attention_aiter(None, batch)
        self.assertEqual(method, handler.AttnForwardMethod.MHA)

    def test_over_capacity_extend_uses_mha_during_graph_capture(self):
        batch = self._extend_batch()
        capture_cases = [
            ("torch_compile_warmup", "is_in_torch_compile_warmup", True),
            ("pcg_capture_stream", "get_pcg_capture_stream", object()),
        ]
        for name, flag, value in capture_cases:
            with (
                self.subTest(case=name),
                patch.object(handler, "_support_mha_one_shot", return_value=False),
                patch.object(
                    handler, "is_in_tc_piecewise_cuda_graph", return_value=True
                ),
                patch.object(handler, flag, return_value=value),
            ):
                method = handler.handle_attention_aiter(None, batch)
            self.assertEqual(method, handler.AttnForwardMethod.MHA)

        with (
            self.subTest(case="cuda_stream_capturing"),
            patch.object(handler, "_support_mha_one_shot", return_value=False),
            patch.object(handler, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(handler.torch.cuda, "is_available", return_value=True),
            patch.object(
                handler.torch.cuda, "is_current_stream_capturing", return_value=True
            ),
        ):
            method = handler.handle_attention_aiter(None, batch)
        self.assertEqual(method, handler.AttnForwardMethod.MHA)


if __name__ == "__main__":
    unittest.main()
