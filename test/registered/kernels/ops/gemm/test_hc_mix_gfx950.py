"""gfx950 Gluon hyper-connection mix through ``GatedResidual``.

``GatedResidual`` takes the ported gfx950 Gluon mix kernels in ``kernels/ops/gemm/hc_mix_gluon_gfx950.py``
and the projection epilogue and residual combine in ``kernels/ops/elementwise/hc_residual_gfx950.py`` under
``SGLANG_ROCM_GFX950_HC``. Each case compares the same weights against the in-tree mix and
combine.
"""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.hyperconnection import _Gfx950Combine
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_ON_GFX950 = is_hip() and torch.cuda.is_available() and is_gfx95_supported()


def _config():
    from sglang.srt.layers.hyperconnection import HyperConnectionConfig

    # Qwen4-Exp shapes: HS=2560, HC=4, R=320.
    return HyperConnectionConfig(
        hidden_size=2560, hc_lowrank=320, hc_per_branch_norm=True
    )


def _layers():
    from sglang.srt.layers.hyperconnection import GatedResidual

    torch.manual_seed(0)
    ref = GatedResidual(_config()).cuda().bfloat16()
    with torch.no_grad():
        for p in ref.parameters():
            p.copy_(torch.randn_like(p) * 0.02)
    with envs.SGLANG_ROCM_GFX950_HC.override(True):
        gfx950 = GatedResidual(_config()).cuda().bfloat16()
    gfx950.load_state_dict(ref.state_dict())
    return ref, gfx950


@unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
class TestHCMixGfx950(CustomTestCase):
    def _mix_and_combine(self, rows):
        ref, gfx950 = _layers()
        self.assertTrue(gfx950._gfx950_hc_ok)
        self.assertFalse(ref._gfx950_hc_ok)
        # Scale branch b by b + 1 so a kernel that mixes up per-branch norms fails.
        scale = torch.arange(1, 5, device="cuda", dtype=torch.float32)[:, None]
        h = (torch.randn(rows, 4, 2560, device="cuda") * scale).flatten(1).bfloat16()
        y = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            m_ref, res_ref = ref.mix(h)
            out_ref = ref.combine(y, res_ref)
            m, res = gfx950.mix(h)
            out = gfx950.combine(y, res)
            out_normalized, next_norm = gfx950.combine_and_normalize(
                y, res, gfx950.hc_norm
            )
        torch.testing.assert_close(m, m_ref, atol=0.02, rtol=0.02)
        torch.testing.assert_close(out, out_ref, atol=0.02, rtol=0.02)
        torch.testing.assert_close(out_normalized, out, atol=0, rtol=0)
        # The gfx950 combines leave the next per-branch norm to the next mix.
        self.assertIsNone(next_norm)
        return res

    def test_decode_rows_match_in_tree_mix(self):
        res = self._mix_and_combine(rows=128)
        # Decode rows carry the kernel's inject logits to the elementwise combine.
        self.assertIsNotNone(res[2])

    def test_prefill_rows_match_in_tree_mix(self):
        res = self._mix_and_combine(rows=1024)
        # Prefill rows carry the projection epilogue's inject logits to the combine.
        self.assertIsInstance(res[2], _Gfx950Combine)

    def test_prefill_rows_off_the_tile_grid_match_in_tree_mix(self):
        res = self._mix_and_combine(rows=777)
        self.assertIsInstance(res[2], _Gfx950Combine)


class TestHCMixGfx950Switch(CustomTestCase):
    def test_switch_off_keeps_the_in_tree_mix(self):
        from sglang.srt.layers.hyperconnection import GatedResidual

        with envs.SGLANG_ROCM_GFX950_HC.override(False):
            layer = GatedResidual(_config())
        self.assertFalse(layer._gfx950_hc_ok)


if __name__ == "__main__":
    unittest.main()
