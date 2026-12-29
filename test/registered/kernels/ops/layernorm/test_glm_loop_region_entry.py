"""`try_enter_region` must reproduce `_enter_region`'s eager blend,
damp gate and clone bit for bit.

beta is bit-exact on these inputs only: rms_norm and the gate GEMV sum in a different fp32 order.
"""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
# backend-specific: the ROCm Triton build (wave64) is what GLM LoopLM decode runs on MI35x
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")


class TestGlmLoopRegionEntry(CustomTestCase):
    def _eager(self, layer, h):
        from sglang.srt.models.glm_loop import blend_cycle_output, damp_beta

        layout, state = layer.loop_layout, layer.loop_state
        if layer.layer_id != layout.first_cycle_start:
            h = blend_cycle_output(h, state.cycle_input, state.beta)
        if layer.layer_id < layout.first_coda_slot:
            gate = layer.loop_damp_gates[layout.cycle_index(layer.layer_id)]
            state.beta = damp_beta(gate, h)
            state.cycle_input = h
            h = h.clone()
        else:
            state.cycle_input = None
            state.beta = None
        return h

    @torch.no_grad()
    def test_matches_eager_enter_region(self):
        from sglang.srt.models.deepseek_common.amd.glm_loop_hip import try_enter_region

        torch.manual_seed(0)
        hidden = 6144
        gates = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, 1).cuda().to(torch.bfloat16) for _ in range(2)]
        )
        layout = types.SimpleNamespace(
            first_cycle_start=3, first_coda_slot=40, cycle_index=lambda s: s // 20
        )
        for m in (1, 4, 13, 64):
            states = [types.SimpleNamespace(cycle_input=None, beta=None) for _ in "ab"]
            for layer_id in (3, 20, 40):  # first entry, mid-cycle entry, coda
                outs = []
                for fused, state in zip((False, True), states):
                    layer = types.SimpleNamespace(
                        layer_id=layer_id,
                        loop_layout=layout,
                        loop_state=state,
                        loop_damp_gates=gates,
                    )
                    torch.manual_seed(layer_id + m)
                    h = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 3
                    if fused:
                        out = try_enter_region(layer, h)
                        self.assertIsNotNone(out)
                    else:
                        out = self._eager(layer, h)
                    outs.append(out)
                torch.testing.assert_close(outs[1], outs[0], rtol=0, atol=0)
                for name in ("cycle_input", "beta"):
                    a, b = getattr(states[0], name), getattr(states[1], name)
                    if a is None:
                        self.assertIsNone(b)
                    else:
                        torch.testing.assert_close(b, a, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
