# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

HEADS = 8
HEAD_DIM = 128
SEQ = 1024


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip, "needs a ROCm GPU"
)
class TestRocmMhaV4Dispatch(unittest.TestCase):
    def setUp(self):
        try:
            from sglang.multimodal_gen.runtime.layers.attention.backends import (
                aiter as backend,
            )
        except ImportError as exc:
            self.skipTest(f"AITer backend unavailable: {exc}")
        self.backend = backend
        self.impl = backend.AITerImpl(
            num_heads=HEADS, head_size=HEAD_DIM, softmax_scale=HEAD_DIM**-0.5
        )
        torch.manual_seed(0)
        shape = (1, SEQ, HEADS, HEAD_DIM)
        self.q, self.k, self.v = (
            torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)
        )

    def _sdpa_reference(self, scale=HEAD_DIM**-0.5):
        q, k, v = (t.permute(0, 2, 1, 3).float() for t in (self.q, self.k, self.v))
        out = F.scaled_dot_product_attention(q, k, v, scale=scale)
        return out.permute(0, 2, 1, 3)

    def _forward(self, impl, *, v4):
        # Both kernels can match SDPA, so also rule out silent fallback.
        if v4:
            target, forbidden = self.backend.aiter, "flash_attn_func"
        else:
            target, forbidden = self.backend, "_flash"
        with (
            mock.patch.object(self.backend, "_ROCM_MHA_V4_ENABLED", v4),
            mock.patch.object(
                target, forbidden, side_effect=AssertionError(f"unexpected {forbidden}")
            ),
        ):
            return impl._forward_bf16(self.q, self.k, self.v)

    def test_flag_on_matches_fp32_sdpa_reference(self):
        if self.backend._MHA_V4 is None:
            self.skipTest("MHA v4 is not available in this aiter build")
        out = self._forward(self.impl, v4=True)
        torch.testing.assert_close(
            out.float(), self._sdpa_reference(), atol=3e-2, rtol=3e-2
        )

    def test_cross_attention_respects_custom_scale(self):
        """Switching dense BF16 kernels must preserve the requested softmax scale."""
        scale = 0.125
        self.k = self.k[:, : SEQ // 2]
        self.v = self.v[:, : SEQ // 2]
        impl = self.backend.AITerImpl(HEADS, HEAD_DIM, softmax_scale=scale)
        ref = self._sdpa_reference(scale)
        flags = (False, True) if self.backend._MHA_V4 is not None else (False,)
        for enabled in flags:
            with self.subTest(v4=enabled):
                out = self._forward(impl, v4=enabled)
                torch.testing.assert_close(out.float(), ref, atol=3e-2, rtol=3e-2)

    def test_flag_off_keeps_the_fmha_v3_path(self):
        out = self._forward(self.impl, v4=False)
        torch.testing.assert_close(
            out.float(), self._sdpa_reference(), atol=3e-2, rtol=3e-2
        )


if __name__ == "__main__":
    unittest.main()
