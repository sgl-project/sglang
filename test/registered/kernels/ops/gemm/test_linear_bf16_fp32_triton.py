"""The Triton BF16 x BF16 -> FP32 GEMM (SGLANG_OPT_BF16_FP32_GEMM_ALGO=triton).

Checks accuracy against an FP64 reference and that the bits do not depend on where
the operands live, on DeepSeek-V4.1-Flash TP4 shapes. cuBLAS FP32-output bits change
for operands that are not 16-byte aligned; see
benchmark/kernels/gemm/repro_cublas_bf16_fp32_sm80.py.
Also checks both dispatch sites: linear_bf16_fp32 and the FP32-output LM head.
Runs on any CUDA GPU.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import bf16_fp32
from sglang.kernels.ops.gemm.bf16_fp32_triton import linear_bf16_fp32_triton
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

# (M, N, K): LM head / draft head, indexer and compressor projections, router.
SHAPES = (
    (1, 32320, 5120),
    (5, 32320, 5120),
    (5, 32320, 256),
    (128, 512, 5120),
    (710, 512, 5120),
    (256, 384, 5120),
    (9, 384, 5120),
    (710, 128, 512),
    (4, 32, 5120),
    (3, 1, 5376),
    (65, 384, 5120),
    (32, 32320, 5120),
    (256, 32320, 5120),
)
OFFSETS = (1, 2, 4, 8, 64, 1024)


def _operands(m, n, k):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda").bfloat16()
    w = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    return x, w


def _shifted(t, offset):
    buf = torch.empty(t.numel() + offset, dtype=t.dtype, device=t.device)
    view = buf[offset:].view(t.shape)
    view.copy_(t)
    return view


class TestLinearBf16Fp32Triton(CustomTestCase):
    def test_accurate(self):
        for m, n, k in SHAPES:
            with self.subTest(m=m, n=n, k=k):
                x, w = _operands(m, n, k)
                exact = x.double() @ w.double().T
                got = linear_bf16_fp32_triton(x, w)
                self.assertEqual(got.dtype, torch.float32)
                self.assertLessEqual(
                    (got.double() - exact).norm().item(), 1e-5 * exact.norm().item()
                )
                # FP32 accumulation, rounded once to BF16, should nearly always
                # land on the correctly rounded product.
                wrong = (got.bfloat16() != exact.bfloat16()).sum().item()
                self.assertLessEqual(wrong, max(2, 0.004 * exact.numel()))

    def test_bits_do_not_depend_on_addresses(self):
        for m, n, k in SHAPES:
            with self.subTest(m=m, n=n, k=k):
                x, w = _operands(m, n, k)
                first = linear_bf16_fp32_triton(x, w).clone()
                for offset in OFFSETS:
                    self.assertTrue(
                        torch.equal(
                            linear_bf16_fp32_triton(_shifted(x, offset), w), first
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            linear_bf16_fp32_triton(x, _shifted(w, offset)), first
                        )
                    )

    def test_out_and_leading_dims(self):
        x, w = _operands(6, 384, 5120)
        out = torch.empty(2, 3, 384, device="cuda", dtype=torch.float32)
        got = linear_bf16_fp32_triton(x.view(2, 3, 5120), w, out)
        self.assertEqual(got.data_ptr(), out.data_ptr())
        self.assertTrue(torch.equal(got.view(6, 384), linear_bf16_fp32_triton(x, w)))
        self.assertEqual(linear_bf16_fp32_triton(x[:0], w).shape, (0, 384))

    def test_output_past_int32_elements(self):
        """A 14k-row prompt over a 151936-wide vocabulary has over 2**31 logits."""
        rows, columns = 14336, 151936
        self.assertGreater(rows * columns, 2**31)
        if torch.cuda.mem_get_info()[0] < 12 << 30:
            self.skipTest("needs 12 GiB of free GPU memory")
        x, w = _operands(rows, columns, 64)
        got = linear_bf16_fp32_triton(x, w)
        for part in (slice(0, 64), slice(14100, 14164), slice(rows - 64, rows)):
            exact = x[part].double() @ w.double().T
            self.assertLessEqual(
                (got[part].double() - exact).norm().item(), 1e-5 * exact.norm().item()
            )


@patch.object(bf16_fp32, "TRITON_SELECTED", True)
class TestTritonDispatch(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")

    def _fp32_output_head(self, vocab):
        return LogitsProcessor(
            SimpleNamespace(vocab_size=vocab, enable_lm_head_output_fp32=True)
        )

    def _calls(self, fn):
        """(result of fn, number of Triton GEMM calls it made)."""
        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32_triton.linear_bf16_fp32_triton",
            side_effect=linear_bf16_fp32_triton,
        ) as gemm:
            return fn(), gemm.call_count

    def test_batch_invariant_mode_keeps_its_matmul(self):
        """Triton's tiles change with M, so deterministic inference must not use it."""
        x, w = _operands(17, 384, 5120)
        states, head = _operands(17, 32320, 5120)
        lm_head = SimpleNamespace(weight=head)
        processor = self._fp32_output_head(32320)
        for name, fn in (
            ("linear_bf16_fp32", lambda m: bf16_fp32.linear_bf16_fp32(x[:m], w)),
            ("lm_head", lambda m: processor._compute_lm_head(states[:m], lm_head)),
        ):
            with self.subTest(site=name):
                self.assertEqual(self._calls(lambda: fn(17))[1], 1)
                with set_batch_invariant_mode(True):
                    one, calls_one = self._calls(lambda: fn(1))
                    many, calls_many = self._calls(lambda: fn(17))
                self.assertEqual((calls_one, calls_many), (0, 0))
                self.assertTrue(torch.equal(one, many[:1]))

    def test_lm_head_reports_its_split_workspace(self):
        """lm_head_scratch_bytes is what the Triton LM head allocates beside its logits
        for the planned logprob chunks, and nothing for row counts that never run."""
        for vocab, total, chunk_size, splits in (
            (2048, 1024, 0, True),
            (2048, 1500, 0, False),
            (2048, 2500, 2048, True),  # only the last chunk splits
            (2048, 2500, 1000, True),
            (4000, 2048, 2048, False),  # TP8 shard of a 32000-wide vocabulary
            (32320, 256, 0, False),
        ):
            with self.subTest(vocab=vocab, total=total, chunk_size=chunk_size):
                processor = self._fp32_output_head(vocab)
                processor.input_logprob_processor.logprobs_chunk_size = chunk_size
                states, weight = _operands(total, vocab, 4096)
                lm_head = SimpleNamespace(weight=weight)
                reserved, per_row = processor.lm_head_scratch_bytes(states, lm_head)
                self.assertEqual(per_row, 0)
                self.assertEqual(reserved > 0, splits)
                peaks = []
                for chunk in states.split(chunk_size or total):
                    out = torch.empty(len(chunk), vocab, device="cuda")
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    processor._compute_lm_head(chunk, lm_head, out=out)
                    peaks.append(torch.cuda.max_memory_allocated() - before)
                # The allocator may round a block up by less than 1 MiB.
                self.assertGreaterEqual(max(peaks), reserved)
                self.assertLess(max(peaks) - reserved, 1 << 20)


if __name__ == "__main__":
    unittest.main()
