"""The fused FlyDSL GDN prefill's staged fallback against Triton on gfx950.

At a TP4 shape of Qwen3.8-Flash-Next (4 key / 12 value heads), AITER's speed
heuristic declines a batch with one long sequence, so the fused kernel runs
#39595's staged path and fills the radix track snapshot from its per-chunk
``h``. Output, final state and snapshot must match Triton's, which writes the
snapshot in-kernel, for sequences resumed from a cached prefix state.
"""

import unittest

import torch

from sglang.srt.layers.attention.linear.kernels.gdn_flydsl import (
    FlyDSLFusedGDNKernel,
    create_flydsl_gdn_kernel,
)
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.utils.device import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 FlyDSL kernels")
class TestFlyDSLFusedGDNFallback(CustomTestCase):
    def test_declined_batch_matches_triton(self):
        kernel = create_flydsl_gdn_kernel(torch.bfloat16)
        if not isinstance(kernel, FlyDSLFusedGDNKernel):
            self.skipTest("the installed AITER lacks the fused GDN prefill")
        torch.manual_seed(0)
        dev, Hk, Hv, D = "cuda", 4, 12, 128
        seq_lens = [2048, 200]
        T = sum(seq_lens)
        q = torch.randn(1, T, Hk, D, dtype=torch.bfloat16, device=dev)
        k = torch.randn(1, T, Hk, D, dtype=torch.bfloat16, device=dev)
        v = torch.randn(1, T, Hv, D, dtype=torch.bfloat16, device=dev)
        g = -torch.rand(1, T, Hv, device=dev) * 0.5
        beta = torch.rand(1, T, Hv, device=dev)
        # Both sequences resume from a cached prefix state; slot 0 is the sink.
        pool = (torch.randn(3, Hv, D, D, device=dev) * 0.1).to(torch.bfloat16)
        cache_indices = torch.tensor([1, 2], dtype=torch.int32, device=dev)
        cu_seqlens = torch.tensor([0, *seq_lens], dtype=torch.int32, device=dev).cumsum(
            0, dtype=torch.int32
        )
        track_chunk_idx = torch.tensor([17, 2], dtype=torch.int32, device=dev)
        self.assertFalse(
            kernel._fused_supported(q, k, v, g, beta, pool, max_seqlen=max(seq_lens)),
            "AITER's heuristic must decline this batch for the test to cover the fallback",
        )

        def run(kern, **kwargs):
            state = pool.clone()
            track = torch.full((2, Hv, D, D), float("nan"), device=dev)
            o, _, _ = kern.extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=state,
                cache_indices=cache_indices,
                query_start_loc=cu_seqlens,
                track_state=track,
                track_chunk_idx=track_chunk_idx,
                **kwargs,
            )
            return o, state, track

        metadata = kernel.build_prefill_metadata(seq_lens, cu_seqlens=cu_seqlens)
        o, state, track = run(kernel, prefill_metadata=metadata)
        o_ref, state_ref, track_ref = run(TritonGDNKernel())

        torch.testing.assert_close(o, o_ref, atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(state, state_ref, atol=2e-2, rtol=1e-2)
        # The staged path's h is bf16; Triton's snapshot is fp32.
        torch.testing.assert_close(
            track, track_ref.to(torch.bfloat16).float(), atol=2e-2, rtol=1e-2
        )


if __name__ == "__main__":
    unittest.main()
