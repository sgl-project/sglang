"""CPU-runnable routing tests for the Ascend attention backend's attention_sinks branch.

Mellum 2's sliding-window layers (no attention sinks, no ``logit_cap``) are the
only layers whose routing differs from the generic Ascend backend: without FIA
they take the attention_sinks branch, because the generic path neither applies
the sliding window nor uses the SWA block tables. These tests pin that down and
check that every other layer keeps the routing the backend always had.

``extra-a-test-npu`` runs on a CPU-only runner, so this file must not import the
NPU-only packages. The fused per-layer RoPE tests need an NPU and live in
``test_npu_ascend_mellum2_per_layer_rope_npu.py``.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu

maybe_stub_npu()

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def _routing_before_mellum2(layer, sinks, use_fia: bool) -> bool:
    """The condition the backend used before Mellum 2 needed the sinks path."""
    return sinks is not None or (
        layer.sliding_window_size is not None
        and layer.sliding_window_size > -1
        and use_fia
    )


class TestAscendSwaSinksRouting(CustomTestCase):
    """Which layers take the attention_sinks branch in forward_extend / forward_decode."""

    def _backend(
        self, hybrid_swa: bool, use_fia: bool = False, is_mellum: bool = False
    ):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.is_hybrid_swa = hybrid_swa
        backend.use_fia = use_fia
        backend.is_mellum = is_mellum
        return backend

    def test_mellum2_swa_layers_take_the_sinks_path_without_fia(self):
        # Mellum2: hybrid SWA, no sinks, no logit cap.
        backend = self._backend(hybrid_swa=True, is_mellum=True)
        layer = SimpleNamespace(sliding_window_size=1024, logit_cap=0.0)
        self.assertTrue(backend._takes_sinks_path(layer, None))

    def test_other_swa_layers_without_logit_cap_keep_the_generic_path(self):
        # Gemma 3 style: hybrid SWA, no sinks, logit_cap == 0, but not Mellum2.
        backend = self._backend(hybrid_swa=True)
        layer = SimpleNamespace(sliding_window_size=1024, logit_cap=0.0)
        self.assertFalse(backend._takes_sinks_path(layer, None))

    def test_swa_layers_with_logit_cap_stay_on_the_generic_path(self):
        # Gemma 2 style soft-capping: the attention_sinks kernels have no logit cap.
        backend = self._backend(hybrid_swa=True)
        layer = SimpleNamespace(sliding_window_size=4096, logit_cap=50.0)
        self.assertFalse(backend._takes_sinks_path(layer, None))

    def test_swa_layers_keep_the_fia_branch(self):
        # Under FIA every SWA layer already took this branch, which is what applies
        # the sliding window there (not the attention_sinks kernels).
        for is_mellum, logit_cap in ((False, 50.0), (False, 0.0), (True, 0.0)):
            backend = self._backend(hybrid_swa=True, use_fia=True, is_mellum=is_mellum)
            layer = SimpleNamespace(sliding_window_size=1024, logit_cap=logit_cap)
            self.assertTrue(backend._takes_sinks_path(layer, None))

    def test_sinks_layers_and_full_attention_layers_are_unchanged(self):
        for is_mellum in (False, True):
            backend = self._backend(hybrid_swa=True, is_mellum=is_mellum)
            sinks = torch.zeros(4)
            self.assertTrue(
                backend._takes_sinks_path(
                    SimpleNamespace(sliding_window_size=None, logit_cap=50.0), sinks
                )
            )
            self.assertFalse(
                backend._takes_sinks_path(
                    SimpleNamespace(sliding_window_size=None, logit_cap=0.0), None
                )
            )
            self.assertFalse(
                backend._takes_sinks_path(
                    SimpleNamespace(sliding_window_size=-1, logit_cap=0.0), None
                )
            )
            self.assertFalse(
                self._backend(hybrid_swa=False, is_mellum=is_mellum)._takes_sinks_path(
                    SimpleNamespace(sliding_window_size=1024, logit_cap=0.0), None
                )
            )

    def test_routing_of_every_non_mellum_layer_is_unchanged(self):
        sinks = torch.zeros(4)
        for hybrid_swa in (False, True):
            for use_fia in (False, True):
                backend = self._backend(hybrid_swa=hybrid_swa, use_fia=use_fia)
                for window in (None, -1, 512, 1024, 4096):
                    for logit_cap in (0.0, 30.0, 50.0):
                        for has_sinks in (False, True):
                            layer = SimpleNamespace(
                                sliding_window_size=window, logit_cap=logit_cap
                            )
                            self.assertEqual(
                                backend._takes_sinks_path(
                                    layer, sinks if has_sinks else None
                                ),
                                _routing_before_mellum2(
                                    layer, sinks if has_sinks else None, use_fia
                                ),
                                (hybrid_swa, use_fia, window, logit_cap, has_sinks),
                            )


if __name__ == "__main__":
    unittest.main()
