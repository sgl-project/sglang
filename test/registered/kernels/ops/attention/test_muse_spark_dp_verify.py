"""An attention-DP verify must agree with four independent TP4 head shards."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_amd_ci(est_time=90, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_gfx95_supported(), "requires MI35x GPUs")
class TestMuseSparkDPVerify(CustomTestCase):
    def _compare(self, num_seqs):
        from sglang.srt.layers.attention import aiter_backend as backend

        self.assertIsNotNone(
            backend.gqa_verify_flydsl, "gfx950 grouped verify requires FlyDSL"
        )
        lengths = [2337, 129, 1983, 2821][:num_seqs]
        lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        cu = torch.arange(num_seqs + 1, device="cuda", dtype=torch.int32) * 8
        pages = num_seqs * ((max(lengths) + 127) // 128)
        table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(
            num_seqs, -1
        )
        q = (
            torch.randn(num_seqs * 8, 128, 64, device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        k = torch.randn(pages, 128, 16, 64, device="cuda").to(torch.float8_e4m3fn)
        v = torch.randn(k.shape, device="cuda")
        # Reserve one channel for an exact per-head tag, independent of softmax weights.
        v[..., 0] = torch.arange(1, 17, device="cuda")
        v = v.to(k.dtype)

        def verify(q, k, v, window):
            out = torch.full_like(q, torch.nan)
            self.assertTrue(
                backend._muse_verify_attention(
                    q=q,
                    k=k,
                    v=v,
                    out=out,
                    cu_seqlens_q=cu,
                    max_seqlen_q=8,
                    seqused_k=lens,
                    seqused_k_i32=lens,
                    block_table=table,
                    softmax_scale=64**-0.5,
                    window_size=window,
                    softcap=0,
                    k_descale=None,
                    v_descale=None,
                    sinks=None,
                    fp8=False,
                    tlx=False,
                )
            )
            return out

        for window, kernel in (
            ((-1, -1), "gqa_verify_flydsl_balanced"),
            ((2046, 0), "swa_verify_flydsl" if num_seqs == 4 else "swa_verify_splitkv"),
        ):
            with self.subTest(num_seqs=num_seqs, window=window):
                with patch.object(
                    backend, kernel, wraps=getattr(backend, kernel)
                ) as launch:
                    result = verify(q, k, v, window)
                    self.assertTrue(launch.called)
                shards = [
                    verify(q4.contiguous(), k4.contiguous(), v4.contiguous(), window)
                    for q4, k4, v4 in zip(q.chunk(4, 1), k.chunk(4, 2), v.chunk(4, 2))
                ]
                # TP4 and DP use different KV splits and round partial sums differently.
                torch.testing.assert_close(
                    result, torch.cat(shards, dim=1), rtol=0.02, atol=0.003
                )

    def test_grouped_full_and_sliding(self):
        torch.manual_seed(52827)
        with published_topology(tp_size=8, ep_size=8, attn_dp_size=8):
            for num_seqs in (1, 3, 4):
                self._compare(num_seqs)


if __name__ == "__main__":
    unittest.main()
