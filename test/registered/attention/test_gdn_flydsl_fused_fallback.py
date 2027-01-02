"""The fused FlyDSL GDN prefill and its staged fallback against Triton on gfx950.

At a TP4 shape of Qwen3.8-Flash-Next (4 key / 12 value heads), AITER's speed
heuristic declines a batch with one long sequence, so the fused kernel runs
#39595's staged path and fills the radix track snapshot from its per-chunk
``h``. Output, final state and snapshot must match Triton's, which writes the
snapshot in-kernel, for sequences resumed from a cached prefix state.

AITER's two-pass kernel writes the snapshots straight into pool slots, bf16 or fp32,
and so does the staged path behind it.
"""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.attention.linear.gdn_backend import use_direct_pool_track_state
from sglang.srt.layers.attention.linear.kernels.gdn_flydsl import (
    FlyDSLFusedGDNKernel,
    _load_aiter_fused_gdn,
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
        fused = _load_aiter_fused_gdn("gdn_fused_prefill")
        if fused is None:
            self.skipTest("the installed AITER lacks the fused GDN prefill")
        kernel = FlyDSLFusedGDNKernel(*fused)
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

    def test_pool_takes_snapshots_in_its_slots(self):
        if _load_aiter_fused_gdn("gdn_two_pass_prefill") is None:
            self.skipTest("the installed AITER lacks the two-pass GDN prefill")
        for state_dtype in (torch.bfloat16, torch.float32):
            with self.subTest(state_dtype=state_dtype):
                self._check_snapshots_in_slots(state_dtype)

    def _check_snapshots_in_slots(self, state_dtype):
        kernel = create_flydsl_gdn_kernel(state_dtype)
        self.assertTrue(use_direct_pool_track_state(kernel))
        torch.manual_seed(0)
        dev, Hk, Hv, D = "cuda", 4, 12, 128
        for seq_lens in ([2048, 200, 65], [300]):
            n, T = len(seq_lens), sum(seq_lens)
            q, k = (
                torch.randn(1, T, Hk, D, dtype=torch.bfloat16, device=dev)
                for _ in range(2)
            )
            v = torch.randn(1, T, Hv, D, dtype=torch.bfloat16, device=dev)
            g = -torch.rand(1, T, Hv, device=dev) * 0.5
            beta = torch.rand(1, T, Hv, device=dev)
            pool = (torch.randn(9, Hv, D, D, device=dev) * 0.1).to(state_dtype)
            cu_seqlens = torch.tensor(
                [0, *seq_lens], dtype=torch.int32, device=dev
            ).cumsum(0, dtype=torch.int32)
            # The last row of three is untracked: its slot must stay as it is.
            track_chunk_idx = torch.tensor([3, 2, -1], dtype=torch.int32, device=dev)
            track_slots = torch.tensor([7, 5, 8], device=dev)
            metadata = kernel.build_prefill_metadata(seq_lens, cu_seqlens=cu_seqlens)

            def run(kern):
                state = pool.clone()
                o, _, _ = kern.extend(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=state,
                    cache_indices=torch.arange(1, n + 1, dtype=torch.int32, device=dev),
                    query_start_loc=cu_seqlens,
                    track_state=state,
                    track_chunk_idx=track_chunk_idx[:n],
                    track_state_indices=track_slots[:n],
                    prefill_metadata=metadata,
                )
                return o, state

            o_ref, state_ref = run(TritonGDNKernel())
            tracked = track_slots[:n][track_chunk_idx[:n] >= 0].tolist()
            written = {*range(n + 1), *tracked}
            others = [slot for slot in range(len(pool)) if slot not in written]
            for path, gate in (
                ("fused", kernel._fused_supported),
                ("staged", lambda *args, **kwargs: False),
            ):
                with (
                    self.subTest(path=path, seq_lens=seq_lens),
                    mock.patch.object(kernel, "_fused_supported", gate),
                    mock.patch.object(
                        kernel, "_fused_fn", wraps=kernel._fused_fn
                    ) as fused_fn,
                    mock.patch.object(
                        kernel, "_prefill_fn", wraps=kernel._prefill_fn
                    ) as staged_fn,
                ):
                    o, state = run(kernel)
                    # Neither path may end in Triton, whose results would pass.
                    self.assertEqual(fused_fn.called, path == "fused")
                    self.assertEqual(staged_fn.called, path == "staged")
                    if path == "fused":
                        self.assertEqual(
                            fused_fn.call_args.kwargs["max_seqlen"], max(seq_lens)
                        )
                    torch.testing.assert_close(o, o_ref, atol=2e-2, rtol=1e-2)
                    # Slot 0 is the staged path's sink for untracked rows; nothing
                    # reads it.
                    torch.testing.assert_close(
                        state[1:], state_ref[1:], atol=2e-2, rtol=1e-2
                    )
                    self.assertTrue(torch.equal(state[others], pool[others]))


if __name__ == "__main__":
    unittest.main()
