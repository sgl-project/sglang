"""AITER MLA dispatch inside a breakable CUDA graph. Pure Python: the graph-capture
checks are patched, so it runs on CPU."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common import attention_backend_handler as abh
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
    AttnForwardMethod,
)
from sglang.test.test_utils import CustomTestCase


class TestAiterGraphCaptureDispatch(CustomTestCase):
    """Decode captured in a breakable graph must stay on absorbed MLA: the KV cache
    holds compressed rows, and the MHA path reads them as full-width rows."""

    def _dispatch(self, forward_mode, in_breakable):
        attn = SimpleNamespace(
            current_attention_backend="aiter", rocm_fused_decode_mla=True
        )
        batch = SimpleNamespace(forward_mode=forward_mode)
        with (
            mock.patch.object(
                abh, "is_in_breakable_cuda_graph", return_value=in_breakable
            ),
            mock.patch.object(abh, "is_in_tc_piecewise_cuda_graph", return_value=False),
        ):
            return abh.handle_attention_aiter(attn, batch)

    def test_decode_in_breakable_graph_uses_absorbed_mla(self):
        for mode in (ForwardMode.DECODE, ForwardMode.IDLE):
            with self.subTest(mode=mode):
                self.assertEqual(self._dispatch(mode, True), AttnForwardMethod.MLA)

    def test_extend_in_breakable_graph_keeps_mha(self):
        self.assertEqual(
            self._dispatch(ForwardMode.EXTEND, True), AttnForwardMethod.MHA
        )


if __name__ == "__main__":
    unittest.main()
