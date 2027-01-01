"""Guards eager BF16 intermediate rounding and K-only partial/text RoPE."""

import itertools
import json
import unittest

import torch

from sglang.kernels.ops.attention.rotary_triton import native_bf16_rope
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestDMTPNativeRope(CustomTestCase):
    def test_native_rounding_and_layout(self):
        torch.manual_seed(42)
        rope = MRotaryEmbedding(
            256,
            64,
            262144,
            10000000,
            True,
            torch.bfloat16,
            mrope_section=[11, 11, 10],
            mrope_interleaved=True,
        ).cuda()
        for bs, kv_only, strided in itertools.product(
            (1, 8, 32), (False, True), (False, True)
        ):
            with self.subTest(bs=bs, kv_only=kv_only, strided=strided):
                n = bs * (9 if kv_only else 8)
                # Include unequal Q/K head counts and multiple K heads.
                qh, kh = (4, 1) if bs != 8 else (6, 2)
                qkv = torch.randn(
                    n, (qh + 2 * kh) * 256, device="cuda", dtype=torch.bfloat16
                )
                q, k, _ = qkv.split((qh * 256, kh * 256, kh * 256), dim=-1)
                if not strided:
                    q, k = q.contiguous(), k.contiguous()
                q_before, k_before = q.clone(), k.clone()
                pos = torch.arange(n * 2, device="cuda", dtype=torch.int64)[::2] + 2048
                pos[:6] = torch.tensor([0, 1, 63, 8192, 262142, 262143], device="cuda")
                ref_q, ref_k = rope.forward_native(pos, q, k)
                out_q, out_k = native_bf16_rope(
                    pos, None if kv_only else q, k, rope.cos_sin_cache
                )
                pairs = (
                    [(ref_k, out_k)] if kv_only else [(ref_q, out_q), (ref_k, out_k)]
                )
                errors = [
                    {
                        "max_abs_diff": (a.float() - b.float()).abs().max().item(),
                        "mismatch_fraction": (a != b).float().mean().item(),
                    }
                    for a, b in pairs
                ]
                print(
                    json.dumps(
                        {
                            "bs": bs,
                            "kv_only": kv_only,
                            "strided": strided,
                            "errors": errors,
                        }
                    )
                )
                for a, b in pairs:
                    self.assertTrue(torch.equal(a, b), errors)
                self.assertTrue(torch.equal(q, q_before))
                self.assertTrue(torch.equal(k, k_before))
                # Replays may not rotate an already modified input.
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.graph(graph, stream=stream):
                    gq, gk = native_bf16_rope(
                        pos, None if kv_only else q, k, rope.cos_sin_cache
                    )
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(gk, ref_k))
                if not kv_only:
                    self.assertTrue(torch.equal(gq, ref_q))


if __name__ == "__main__":
    unittest.main()
