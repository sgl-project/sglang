import itertools
import unittest

import torch

from sglang.kernels.ops.attention.dsv4 import rope as deepseek_v4_rope
from sglang.kernels.ops.attention.dsv4.norm_rope import (
    fused_q_norm_rope,
    fused_rope_inplace,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# gfx950: fused_q_norm_rope's HIP operation order matches the batched RoPE DeepseekV4 turns on
register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


class TestQRopeStore(CustomTestCase):
    def setUp(self):
        if is_hip():
            previous = deepseek_v4_rope._USE_BATCHED_ROPE
            deepseek_v4_rope.set_batched_rope(True)
            self.addCleanup(deepseek_v4_rope.set_batched_rope, previous)

    def test_exact_output_and_padding(self):
        torch.manual_seed(911)
        freqs = torch.polar(
            torch.ones(8192, 32, device="cuda"), torch.randn(8192, 32, device="cuda")
        )
        for rows in (1, 2, 5, 6, 8, 9, 100, 4095):
            for heads in (8, 16, 32):
                for dtype in (torch.int32, torch.int64):
                    q = torch.randn(
                        rows, heads + 1, 512, device="cuda", dtype=torch.bfloat16
                    )[:, :heads]
                    padding = torch.full(
                        (rows, 64, 512), 7.0, device="cuda", dtype=q.dtype
                    )
                    output = padding[:, :heads]
                    positions = torch.randint(
                        0, 8192, (rows,), device="cuda", dtype=dtype
                    )
                    original = q.clone()
                    expected = q.clone()
                    fused_rope_inplace(expected[..., 448:], None, freqs, positions)
                    fused_q_norm_rope(q, output, None, freqs, positions)
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    torch.testing.assert_close(q, original, rtol=0, atol=0)
                    self.assertTrue((padding[:, heads:] == 7).all().item())

    def test_large_prefill_exact_output_and_padding(self):
        torch.manual_seed(911)
        freqs = torch.polar(
            torch.ones(8192, 32, device="cuda"), torch.randn(8192, 32, device="cuda")
        )
        for rows in (4096, 4097, 65536):
            for dtype in (torch.int32, torch.int64):
                with self.subTest(rows=rows, dtype=dtype):
                    q = torch.randn(rows, 17, 512, device="cuda", dtype=torch.bfloat16)[
                        :, :16
                    ]
                    original = q.clone()
                    expected = q.clone()
                    padding = torch.full(
                        (rows, 64, 512), 7.0, device="cuda", dtype=q.dtype
                    )
                    positions = torch.randint(
                        0, 8192, (rows,), device="cuda", dtype=dtype
                    )
                    fused_rope_inplace(expected[..., 448:], None, freqs, positions)
                    fused_q_norm_rope(q, padding[:, :16], None, freqs, positions)
                    torch.testing.assert_close(
                        padding[:, :16], expected, rtol=0, atol=0
                    )
                    torch.testing.assert_close(q, original, rtol=0, atol=0)
                    self.assertTrue((padding[:, 16:] == 7).all().item())

    def _check_graph_replay(self, rows):
        q = torch.randn(rows, 16, 512, device="cuda", dtype=torch.bfloat16)
        output = torch.zeros(rows, 64, 512, device="cuda", dtype=q.dtype)[:, :16]
        freqs = torch.polar(
            torch.ones(8192, 32, device="cuda"), torch.randn(8192, 32, device="cuda")
        )
        positions = torch.arange(rows, device="cuda") % 8192
        fused_q_norm_rope(q, output, None, freqs, positions)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_q_norm_rope(q, output, None, freqs, positions)
        for _ in range(3):
            q.normal_()
            positions.random_(0, 8192)
            graph.replay()
            expected = q.clone()
            fused_rope_inplace(expected[..., 448:], None, freqs, positions)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_graph_replay(self):
        self._check_graph_replay(6)

    def test_large_prefill_graph_replay(self):
        self._check_graph_replay(4097)

    def test_vector_rope_matches_warp_rope(self):
        if is_hip():
            self.skipTest("SGLANG_OPT_DSV4_ROPE_VEC only switches the CUDA kernel")
        torch.manual_seed(911)
        freqs = torch.polar(
            torch.ones(8192, 32, device="cuda"), torch.randn(8192, 32, device="cuda")
        )
        # Exercise the small warp fallback, both uint4 schedules, and on
        # SM100+ both wide schedules including a partial final block.
        cases = itertools.product(
            (6, 100, 257, 768, 769, 1008, 1009),
            (False, True),
            (torch.int32, torch.int64),
            (False, True),
        )
        for rows, inverse, dtype, with_k in cases:
            with self.subTest(rows=rows, inverse=inverse, dtype=dtype, with_k=with_k):
                q_base = torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16)
                k_base = torch.randn(rows, 1, 512, device="cuda", dtype=torch.bfloat16)
                expected_q, expected_k = q_base.clone(), k_base.clone()
                positions = torch.randint(0, 8192, (rows,), device="cuda", dtype=dtype)
                with envs.SGLANG_OPT_DSV4_ROPE_VEC.override(False):
                    fused_rope_inplace(
                        expected_q[..., 448:],
                        expected_k[..., 448:] if with_k else None,
                        freqs,
                        positions,
                        inverse,
                    )
                with envs.SGLANG_OPT_DSV4_ROPE_VEC.override(True):
                    fused_rope_inplace(
                        q_base[..., 448:],
                        k_base[..., 448:] if with_k else None,
                        freqs,
                        positions,
                        inverse,
                    )
                self.assertTrue(
                    torch.equal(q_base.view(torch.int16), expected_q.view(torch.int16))
                )
                self.assertTrue(
                    torch.equal(k_base.view(torch.int16), expected_k.view(torch.int16))
                )

    def test_vector_rope_unaligned_heads_fall_back(self):
        if is_hip():
            self.skipTest("SGLANG_OPT_DSV4_ROPE_VEC only switches the CUDA kernel")
        torch.manual_seed(911)
        freqs = torch.polar(
            torch.ones(8192, 32, device="cuda"), torch.randn(8192, 32, device="cuda")
        )
        # A 132-byte stride requires the warp kernel. A 144-byte stride
        # or 16-byte base offset allows uint4 but excludes 256-bit accesses.
        positions = torch.randint(0, 8192, (1008,), device="cuda")
        for on_k, (width, offset) in itertools.product(
            (False, True), ((66, 0), (72, 0), (80, 8))
        ):
            with self.subTest(on_k=on_k, width=width, offset=offset):
                q = torch.randn(
                    1008, 64, 64 if on_k else width, device="cuda", dtype=torch.bfloat16
                )
                k = torch.randn(
                    1008, 1, width if on_k else 64, device="cuda", dtype=torch.bfloat16
                )
                expected_q, expected_k = q.clone(), k.clone()
                for enabled, a, b in ((False, expected_q, expected_k), (True, q, k)):
                    with envs.SGLANG_OPT_DSV4_ROPE_VEC.override(enabled):
                        fused_rope_inplace(
                            a[..., :64] if on_k else a[..., offset : offset + 64],
                            b[..., offset : offset + 64] if on_k else b[..., :64],
                            freqs,
                            positions,
                        )
                self.assertTrue(
                    torch.equal(q.view(torch.int16), expected_q.view(torch.int16))
                )
                self.assertTrue(
                    torch.equal(k.view(torch.int16), expected_k.view(torch.int16))
                )


if __name__ == "__main__":
    unittest.main()
