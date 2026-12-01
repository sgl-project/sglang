"""KimiK3DeltaAttention.forward: the fused gated o_norm + o_proj result replaces
o_proj (it must not be fed through o_proj again)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _layer(fused_out):
    core = torch.zeros(1, 2, 3, 4)
    gate = torch.zeros(2, 12)
    finished = torch.ones(2, 12)
    o_proj = MagicMock(return_value=(torch.full((2, 5), 7.0), None))
    return SimpleNamespace(
        _forward_core=MagicMock(return_value=(core, gate, False, 2)),
        _k3_onorm_oproj=MagicMock(return_value=fused_out),
        _finish_o_norm=MagicMock(return_value=finished),
        all_reduce_fusion=False,
        o_proj=o_proj,
    )


def _batch(verify):
    mode = SimpleNamespace(is_target_verify=lambda: verify)
    return SimpleNamespace(forward_mode=mode)


class TestKdaOnormOprojDispatch(CustomTestCase):
    def test_fused_result_skips_o_proj(self):
        fused = torch.full((2, 5), 3.0)
        layer = _layer(fused)
        out = KimiK3DeltaAttention.forward(layer, None, None, _batch(True), None)
        self.assertIs(out, fused)
        layer.o_proj.assert_not_called()
        layer._finish_o_norm.assert_not_called()

    def test_declined_falls_back_to_norm_then_o_proj(self):
        layer = _layer(None)
        out = KimiK3DeltaAttention.forward(layer, None, None, _batch(True), None)
        layer._finish_o_norm.assert_called_once()
        layer.o_proj.assert_called_once()
        self.assertTrue(torch.equal(out, torch.full((2, 5), 7.0)))

    def test_not_tried_outside_target_verify(self):
        layer = _layer(torch.zeros(2, 5))
        KimiK3DeltaAttention.forward(layer, None, None, _batch(False), None)
        layer._k3_onorm_oproj.assert_not_called()
        layer.o_proj.assert_called_once()


if __name__ == "__main__":
    unittest.main()
