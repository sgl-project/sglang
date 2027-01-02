"""Check GGUF decode, Q8_1 offsets and partial MMA tiles against independent FP32 math."""

import unittest
from functools import partial

import gguf
import torch
from gguf import GGMLQuantizationType as Q

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import get_ci_test_range, parallel_compile
from sglang.kernels.ops.gemm.gguf_mmq_few import (
    FORMATS,
    _jit_gguf_mmq_few_module,
    _min_rows,
    _whole_stages,
    can_use_gguf_mmq_few,
    gguf_mmq_few,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf import packed_weight

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMMQFewPolicy(unittest.TestCase):
    def test_crossover(self):
        # Dense crossovers from ggml_cuda_mmq_few_min_ncols in llama.cpp.
        expected = {
            Q.Q3_K: 3,
            Q.Q5_K: 3,
            Q.Q4_K: 4,
            Q.Q6_K: 4,
            Q.IQ4_NL: 4,
            Q.Q8_0: 5,
            Q.IQ3_S: 5,
            Q.IQ4_XS: 6,
        }
        self.assertCountEqual(FORMATS, expected)
        for sm in ((8, 0), (8, 9), (9, 0), (10, 0), (12, 0)):
            self.assertEqual({q: _min_rows(q, sm) for q in FORMATS}, expected)
        for q in FORMATS:
            self.assertEqual(
                _min_rows(q, (12, 1)), 8 if q in (Q.IQ4_NL, Q.IQ4_XS) else 2
            )

    def test_stage_boundaries(self):
        for q in FORMATS:
            for m in (8, 9, 16, 17, 24):
                for n in (3199, 3200):
                    single = (
                        q == Q.Q6_K or m > 16 or (m > 8 and n == 3200 and q != Q.Q8_0)
                    )
                    self.assertEqual(_whole_stages(q, m, n, 2304, 100), single)
                    self.assertTrue(_whole_stages(q, m, n, 2560, 100))
                    self.assertFalse(_whole_stages(q, m, n, 2112, 100))


@unittest.skipUnless(
    torch.cuda.is_available()
    and current_arch().cuda is not None
    and (8, 0) <= current_arch().cuda.capability <= (12, 1),
    "Ampere through Blackwell required",
)
class TestGGUFMMQFew(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.activation_formats = get_ci_test_range(list(FORMATS), [Q.Q4_K])
        parallel_compile(
            partial(_jit_gguf_mmq_few_module, int(q), dtype)
            for q in FORMATS
            for dtype in (torch.bfloat16, torch.float16, torch.float32)
            if dtype == torch.bfloat16 or q in cls.activation_formats
        )

    @torch.inference_mode()
    def test_layout_guards(self):
        x = torch.ones((8, 2048), dtype=torch.float16, device="cuda")
        sm = current_arch().cuda.capability
        for q in FORMATS:
            rows = _min_rows(q, sm)
            weight = torch.from_numpy(packed_weight(q, 1024, 2048, 7)).cuda()
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(q=q.name, dtype=dtype):
                    a = x.to(dtype)
                    self.assertFalse(can_use_gguf_mmq_few(a[: rows - 1], weight, q))
                    self.assertTrue(can_use_gguf_mmq_few(a[:rows], weight, q))
        w = torch.from_numpy(packed_weight(Q.Q4_K, 128, 2048, 7)).cuda()
        self.assertTrue(can_use_gguf_mmq_few(x, w, Q.Q4_K))
        misaligned = torch.empty(w.numel() + 1, device="cuda", dtype=w.dtype)[
            1:
        ].view_as(w)
        for a, b, q in (
            (x, misaligned, Q.Q4_K),
            (x, w[:, :-1].contiguous(), Q.Q4_K),
            (x, w[::2], Q.Q4_K),
            (x[::2], w, Q.Q4_K),
            (x.double(), w, Q.Q4_K),
            (x, w, Q.Q4_0),
            (x, w[:0], Q.Q4_K),
            (x[:, :1024].contiguous(), w[:, :576].contiguous(), Q.Q4_K),
        ):
            self.assertFalse(can_use_gguf_mmq_few(a, b, q))

    @torch.inference_mode()
    def test_activation_dtypes(self):
        for q in self.activation_formats:
            raw = packed_weight(q, 128, 2048, 34)
            weight = torch.from_numpy(raw).cuda()
            ref = torch.from_numpy(gguf.dequantize(raw, q))
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(q=q.name, dtype=dtype):
                    x = torch.randn(
                        8,
                        2048,
                        dtype=dtype,
                        generator=torch.Generator().manual_seed(18),
                    )
                    a = x.cuda()
                    self.assertTrue(can_use_gguf_mmq_few(a, weight, q))
                    y = gguf_mmq_few(a, weight, q)
                    self.assertEqual(y.dtype, dtype)
                    expected = x.float() @ ref.T
                    rel = (y.float().cpu() - expected).norm(dim=1) / expected.norm(
                        dim=1
                    )
                    self.assertLess(rel.max().item(), 0.02)

    @torch.inference_mode()
    def test_projection(self):
        generator = torch.Generator().manual_seed(31533)
        for q in (Q.Q3_K, Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.Q8_0, Q.IQ3_S, Q.IQ4_NL, Q.IQ4_XS):
            # Include a partial final tile and a K split unevenly across warps.
            for n, k, sizes in (
                (132, 2560, (2, 8, 9, 16, 17, 24)),
                (4128, 2048, (13,)),
                # Nine units leave half of the last quantization CTA idle.
                (136, 2304, (8, 17) if q == Q.Q6_K else (17,)),
            ):
                raw = packed_weight(q, n, k, seed=42)
                weight = torch.from_numpy(raw).cuda()
                x = torch.randn(24, k, dtype=torch.bfloat16, generator=generator)
                x[0].zero_()
                x[1, :32].zero_()
                reference = x.float() @ torch.from_numpy(gguf.dequantize(raw, q)).T
                for m in sizes:
                    with self.subTest(q=q.name, n=n, k=k, m=m):
                        y = gguf_mmq_few(x[:m].cuda(), weight, q)
                        self.assertEqual(y.dtype, x.dtype)
                        self.assertEqual(y.shape, (m, n))
                        self.assertEqual(y[0].count_nonzero().item(), 0)
                        delta = (y[1:].float().cpu() - reference[1:m]).norm(dim=1)
                        self.assertLess(
                            (delta / reference[1:m].norm(dim=1)).max().item(), 0.02
                        )


if __name__ == "__main__":
    unittest.main()
