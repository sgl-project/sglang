"""CPU unit tests for when the BF16 low-M FlashInfer kernels are tuned."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.layers.quantization.unquant as unquant
from sglang.test.test_utils import CustomTestCase


class TestBf16LowMKernelsReachable(CustomTestCase):
    def _reachable(
        self,
        *,
        graphs_off: bool,
        torch_compile: bool = False,
        role_switch: bool = False,
        disagg_published: bool = True,
    ) -> bool:
        exec_cfg = SimpleNamespace(
            graph=SimpleNamespace(enable_torch_compile=torch_compile)
        )
        context = SimpleNamespace(
            is_config_namespace_published=lambda name: disagg_published
        )
        disagg = SimpleNamespace(enable_pd_role_switch=role_switch)
        with ExitStack() as stack:
            stack.enter_context(patch.object(unquant, "get_exec", lambda: exec_cfg))
            stack.enter_context(
                patch.object(unquant, "cuda_graph_fully_disabled", lambda: graphs_off)
            )
            stack.enter_context(patch.object(unquant, "get_context", lambda: context))
            stack.enter_context(patch.object(unquant, "get_disagg", lambda: disagg))
            return unquant._bf16_low_m_kernels_reachable()

    def test_graphs_on_tunes(self):
        self.assertTrue(self._reachable(graphs_off=False))

    def test_eager_worker_skips(self):
        # e.g. a PD prefill worker: decode graphs off by role, prefill graph off.
        self.assertFalse(self._reachable(graphs_off=True))

    def test_torch_compile_tunes(self):
        self.assertTrue(self._reachable(graphs_off=True, torch_compile=True))

    def test_role_switch_tunes(self):
        self.assertTrue(self._reachable(graphs_off=True, role_switch=True))

    def test_unpublished_disagg_tunes(self):
        self.assertTrue(self._reachable(graphs_off=True, disagg_published=False))


if __name__ == "__main__":
    unittest.main()
