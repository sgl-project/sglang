"""Numerical coverage for DSpark's SGLang-to-NPU dispatch boundary."""

import os
import unittest
from unittest import mock

import torch
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401

# Undo transfer_to_npu's torch.cuda mocking, matching init_npu_backend().
torch.cuda.is_available = lambda: False
torch.cuda.get_device_capability = lambda device=None: (0, 0)

# triton>=3.6 picks its backend through CudaDriver.is_active(), which becomes
# active as soon as torch.cuda.is_available() is True. transfer_to_npu maps
# torch.cuda onto NPU, so both the Ascend and the NVIDIA driver look active.
# torch_npu<=2.10 shipped this same patch inside transfer_to_npu.
try:
    from triton.backends.nvidia.driver import CudaDriver

    CudaDriver.is_active = staticmethod(lambda: False)
except ImportError:
    pass

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    SoftmaxTemp,
)
from sglang.kernels.ops.speculative.dspark.dspark_draft_model import MarkovGreedyStep
from sglang.kernels.ops.speculative.dspark.dspark_schedule import ScheduleVerifyLensTopk
from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
    BuildOutTokens,
)
from sglang.srt.speculative.dspark_components.dspark_planner import DSparkScheduleConfig
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

# torch_npu returns None from get_device_capability() unless this is set,
# which breaks mega_gate's import-time get_device_sm() during CI Engine import.
os.environ.setdefault("TORCH_NPU_DEVICE_CAPABILITY", "0.0")

register_npu_ci(est_time=90, suite="extra-b-test-1-npu-a3")


class TestDSparkNpuDispatch(CustomTestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_build_out_tokens_matches_full_torch_buffer(self):
        from sgl_kernel_npu.operators import sample

        for bs, gamma in ((0, 7), (1, 0), (33, 7)):
            for len_dtype in (torch.int32, torch.int64):
                for step in (1, 2):
                    with self.subTest(bs=bs, gamma=gamma, dtype=len_dtype, step=step):
                        draft = torch.arange(bs * gamma * step).reshape(
                            bs, gamma * step
                        )
                        draft = (draft + 2**40).npu()[:, ::step]
                        lengths = (
                            (torch.arange(bs * step) // step % (gamma + 1))
                            .to(len_dtype)
                            .npu()[::step]
                        )
                        bonus = (torch.arange(bs * step) - 2**40).npu()[::step]
                        inputs = {
                            "draft_tokens": draft,
                            "correct_len": lengths,
                            "bonus": bonus,
                            "verify_num_draft_tokens": gamma + 1,
                            "gamma": gamma,
                        }
                        reference = dict(
                            inputs,
                            draft_tokens=draft.cpu(),
                            correct_len=lengths.cpu(),
                            bonus=bonus.cpu(),
                        )
                        expected = BuildOutTokens.torch(**reference)
                        with mock.patch.object(
                            sample,
                            "build_out_tokens_triton",
                            wraps=sample.build_out_tokens_triton,
                        ) as kernel:
                            actual = BuildOutTokens.execute(**inputs)
                        kernel.assert_called_once_with(**inputs)
                        self.assertEqual(actual.dtype, torch.int64)
                        self.assertEqual(actual.device, draft.device)
                        self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_placement_uses_first_tensor(self):
        cpu = torch.zeros(1)
        npu = cpu.npu()
        self.assertFalse(inputs_on_cuda(None, cpu, npu))
        self.assertTrue(inputs_on_cuda(None, npu, cpu))

    def test_markov_greedy_matches_native_rounding(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            base = torch.randn(3, 4097, device="npu", dtype=dtype)
            embeds = torch.randn(3, 33, device="npu", dtype=dtype)
            weight = torch.randn(4097, 33, device="npu", dtype=dtype)
            expected = (base + torch.nn.functional.linear(embeds, weight)).argmax(-1)
            actual = MarkovGreedyStep.execute(
                base_logits=base, prev_embeds=embeds, w2_weight=weight
            )
            self.assertTrue(torch.equal(actual, expected))

    def test_argmax_and_accept_match_torch(self):
        from sgl_kernel_npu.operators import sample

        rows, block, vocab = 9, 7, 4097
        logits = torch.randn(rows * block, vocab, device="npu")
        logits[0, 5] = float("nan")
        logits[0, 10] = float("nan")
        logits[1] = -float("inf")
        logits[2, 5] = float("inf")
        logits[2, 10] = float("inf")
        expected_top1 = logits.cpu().argmax(-1)
        with mock.patch.object(sample, "row_argmax", wraps=sample.row_argmax) as kernel:
            actual = sampling_argmax(logits)
        kernel.assert_called_once_with(logits)
        self.assertTrue(torch.equal(actual.cpu(), expected_top1))
        predict = expected_top1.reshape(rows, block)
        candidates = predict.clone()
        candidates[:, 1:] = predict[:, :-1]
        for row in range(rows):
            if row % block < block - 1:
                col = row % block
                candidates[row, col + 1] = (predict[row, col] + 1) % vocab
        lengths = (candidates[:, 1:] == predict[:, :-1]).int().cumprod(1).sum(1)
        bonus = predict[torch.arange(rows), lengths]
        npu_candidates = candidates.npu()
        with mock.patch.object(sample, "row_argmax", wraps=sample.row_argmax) as kernel:
            integrated = AcceptGreedy.execute(
                candidates=npu_candidates,
                target_logits=logits,
                verify_num_draft_tokens=block,
            )
        kernel.assert_called_once_with(logits)
        self.assertEqual(integrated[0].dtype, torch.int32)
        self.assertEqual(integrated[1].dtype, torch.int64)
        self.assertTrue(torch.equal(integrated[0].cpu(), lengths.int()))
        self.assertTrue(torch.equal(integrated[1].cpu(), bonus))

    def test_argmax_fallback_for_unsupported_inputs(self):
        from sgl_kernel_npu.operators import sample

        for logits in (
            torch.randn(3, 4096, device="npu", dtype=torch.float16),
            torch.randn(3, 8192, device="npu")[:, ::2],
            torch.randn(3, 4095, device="npu"),
            torch.randn(65, 4096, device="npu"),
            torch.randn(65, 65535, device="npu"),
            torch.randn(385, 65536, device="npu"),
        ):
            with mock.patch.object(sample, "row_argmax") as kernel:
                actual = sampling_argmax(logits)
            kernel.assert_not_called()
            self.assertTrue(torch.equal(actual.cpu(), logits.cpu().argmax(-1)))

    def test_argmax_shape_boundaries(self):
        from sgl_kernel_npu.operators import sample

        for rows, vocab in ((64, 4096), (65, 65536), (384, 65536)):
            with self.subTest(rows=rows, vocab=vocab):
                logits = torch.randn(rows, vocab, device="npu")
                expected = logits.cpu().argmax(-1)
                with mock.patch.object(
                    sample, "row_argmax", wraps=sample.row_argmax
                ) as kernel:
                    actual = sampling_argmax(logits)
                kernel.assert_called_once_with(logits)
                self.assertEqual(actual.dtype, torch.int64)
                self.assertEqual(actual.device, logits.device)
                self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_schedule_verify_lens_matches_torch(self):
        from sgl_kernel_npu.operators import sample

        cfg = DSparkScheduleConfig(gamma=6, survival_eps=0.1)
        for confidence, budget in (
            (torch.rand(8, 12)[:, ::2], 16),
            (torch.ones(2, 6), 3),
            (torch.rand(8, 6), 0),
            (torch.empty(0, 6), 3),
        ):
            expected = ScheduleVerifyLensTopk.torch(
                confidence=confidence, budget=budget, cfg=cfg
            )
            inputs = {"confidence": confidence.npu(), "budget": budget, "cfg": cfg}
            with mock.patch.object(
                sample,
                "schedule_verify_lens_topk_triton",
                wraps=sample.schedule_verify_lens_topk_triton,
            ) as kernel:
                actual = ScheduleVerifyLensTopk.execute(**inputs)
            kernel.assert_called_once_with(**inputs)
            self.assertEqual(actual.dtype, torch.int32)
            self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_softmax_temperature_mapping(self):
        logits = torch.randn(9, 4097, device="npu")
        temperatures = torch.tensor([0.3, 0.7, 1.2], device="npu")
        actual = SoftmaxTemp.execute(
            logits=logits, temperatures=temperatures, rows_per_request=3
        )
        expected = torch.softmax(
            logits.cpu() / temperatures.cpu().repeat_interleave(3)[:, None], -1
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=3e-5, atol=1e-7)

    def test_npu_mxfp8_lm_head_quantizes_weight_once(self):
        from sglang.srt.models import dspark

        # Non-square head (vocab 4097 != hidden 2048): the case where the
        # transposed [K, N] cache tensors never compare equal to weight.shape,
        # so a layout-mismatched miss check would re-quantize every forward.
        head = torch.nn.Linear(2048, 4097, bias=False).npu()
        hidden = torch.randn(3, 2048, device="npu", dtype=torch.bfloat16)
        with mock.patch.object(
            torch.ops.npu,
            "npu_dynamic_mx_quant",
            wraps=torch.ops.npu.npu_dynamic_mx_quant,
        ) as quant:
            out1 = dspark._npu_mxfp8_lm_head_matmul(hidden, head)
            out2 = dspark._npu_mxfp8_lm_head_matmul(hidden, head)
        # One weight quantization across two forwards; activations re-quantize.
        weight_calls = [
            c for c in quant.call_args_list if c.args[0].shape == head.weight.shape
        ]
        self.assertEqual(len(weight_calls), 1)
        self.assertEqual(quant.call_count, 3)
        self.assertEqual(out1.shape, (3, 4097))
        self.assertEqual(out1.dtype, hidden.dtype)
        torch.testing.assert_close(out1.cpu(), out2.cpu())

    def test_cpu_reference_stays_available(self):
        logits = torch.randn(6, 257)
        temperatures = torch.tensor([0.7, 1.3])
        expected = torch.softmax(
            logits / temperatures.repeat_interleave(3)[:, None], -1
        )
        actual = SoftmaxTemp.execute(
            logits=logits, temperatures=temperatures, rows_per_request=3
        )
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
