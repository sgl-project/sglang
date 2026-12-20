"""SM120 GDN must preserve the output and every byte of the recurrent pool."""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=18, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestFusedGDNPrefill(CustomTestCase):
    def _inputs(self, t, pitch=0, idx=1, strided=False, decay=0.2, wide=False):
        rng = torch.Generator(device="cuda").manual_seed(t + 841)

        def randn(*shape):
            return torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16, generator=rng
            )

        if strided:
            q, k, v = randn(1, t, 80, 128).split([16, 16, 48], dim=2)
        else:
            q, k, v = randn(1, t, 16, 128), randn(1, t, 16, 128), randn(1, t, 48, 128)
        g = -torch.rand((1, t, 48), device="cuda", generator=rng) * decay
        beta = torch.rand(g.shape, device="cuda", generator=rng)
        indices_dtype = torch.int64 if wide else torch.int32
        ids = torch.tensor([idx], device="cuda", dtype=indices_dtype)
        cu = torch.tensor([0, t], device="cuda", dtype=indices_dtype)
        state = (
            torch.randn(4, 48 + pitch, 128, 128, device="cuda", generator=rng) * 0.01
        )
        return (q, k, v, g, beta if wide else beta.bfloat16()), state, ids, cu

    def test_fallback(self):
        from sglang.srt.layers.attention.linear.kernels import gdn_triton

        inputs, pool, ids, cu = self._inputs(1024)
        engine = gdn_triton.TritonGDNKernel()
        opts = dict(
            ssm_states=pool,
            cache_indices=ids,
            query_start_loc=cu,
            sm120_full_prefill=True,
            needs_track_state=False,
        )
        for flags in (
            dict(sm120_full_prefill=False),
            dict(needs_track_state=True),
            dict(inplace_update=False),
            dict(use_qk_l2norm_in_kernel=False),
            dict(track_state=pool),
            dict(chunk_indices=cu, chunk_offsets=cu),
            dict(out=inputs[2], output_indices=cu),
            dict(query_start_loc=cu[:1]),
            dict(ssm_states=pool.bfloat16()),
            dict(cache_indices=ids.expand(2)),
        ):
            with (
                self.subTest(flags=list(flags)),
                patch.object(gdn_triton, "chunk_gated_delta_rule") as ref,
            ):
                result = engine.extend(*inputs, **{**opts, **flags})
                ref.assert_called_once()
                self.assertIs(result, ref.return_value)

    def test_incomplete_chunks(self):
        from sglang.kernels.ops.attention.fla.sm120_gdn import can_fuse_gdn_prefill

        for t in (960, 1025, 8191):
            with self.subTest(t=t):
                inputs, pool, ids, cu = self._inputs(t)
                self.assertFalse(can_fuse_gdn_prefill(*inputs, pool, ids, cu))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120 required",
    )
    @torch.inference_mode()
    def test_chunk_major(self):
        from sglang.kernels.ops.attention.fla.chunk_fwd import (
            chunk_gated_delta_rule_fwd_intra,
        )
        from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum

        # An odd number of chunks exercises the middle tile during reversal.
        (_, k, v, g, beta), _, _, _ = self._inputs(4160)
        g = chunk_local_cumsum(g, chunk_size=64)
        w, u, _ = chunk_gated_delta_rule_fwd_intra(k, v, g, beta)
        packed_w, packed_u, _ = chunk_gated_delta_rule_fwd_intra(
            k, v, g, beta, sm120_chunk_major=True
        )
        for packed, expected in ((packed_w, w), (packed_u, u)):
            self.assertEqual(packed.shape, (1, 65, 48, 64, 128))
            actual = packed.transpose(2, 3).reshape_as(expected)
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120 required",
    )
    @torch.inference_mode()
    def test_equal(self):
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        engine = TritonGDNKernel()
        for case in (
            (1024,),
            (1088, 2, 2, True, 0, True),
            (2048, 0, -1, False, 4),
            (4096, 0, 1, True, 0.1),
            (4160, 2, 2, True, 0.01),
            (8192, 2, 2, False, 0.01, True),
            (16384, 0, 3, False, 0.2),
        ):
            with self.subTest(case=case):
                inputs, a, ids, cu = self._inputs(*case)
                b = a.clone()
                opts = dict(
                    cache_indices=ids, query_start_loc=cu, needs_track_state=False
                )
                ref, _, _ = engine.extend(*inputs, ssm_states=a[:, :48], **opts)
                out, last, h = engine.extend(
                    *inputs, ssm_states=b[:, :48], sm120_full_prefill=True, **opts
                )
                self.assertIsNone(last)
                self.assertIsNone(h)
                for x, y in ((ref, out), (a, b)):
                    self.assertTrue(torch.isfinite(x).all())
                    self.assertTrue(
                        torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                    )


if __name__ == "__main__":
    unittest.main()
